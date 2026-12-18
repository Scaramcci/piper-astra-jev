"""Deciders: Astra (OpenAI / SharesAI Responses API) and Jev (OpenRouter)."""

from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt
from PIL import Image

OPENROUTER_DECISIONS = "https://openrouter.ai/api/alpha/decisions"
OPENAI_RESPONSES = "https://api.openai.com/v1/responses"


def _png_b64(rgb: npt.NDArray[np.uint8], size: int = 512) -> str:
    img = Image.fromarray(rgb)
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _parse_responses_body(response: httpx.Response) -> dict[str, Any]:
    """Accept either direct JSON or streamed SSE ending in `response.completed`."""
    if not response.is_success:
        raise RuntimeError(f"Astra HTTP {response.status_code}: {response.text[:200]}")
    text = response.text.lstrip()
    if text.startswith("{"):
        result = response.json()
    else:
        result = None
        for line in response.text.splitlines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            event = json.loads(line[5:])
            etype = event.get("type")
            if etype in {"error", "response.failed", "response.incomplete"}:
                raise RuntimeError(f"Astra stream error: {etype}")
            if etype == "response.completed":
                result = event.get("response")
    if not isinstance(result, dict) or result.get("status") != "completed" or result.get("error"):
        raise RuntimeError(f"Incomplete Astra response: {result}")
    return result


def _extract_tool_args(result: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """Extract JSON arguments from either a function_call item or structured output_text."""
    items = [i for i in result.get("output", []) if i.get("type") != "reasoning"]
    for item in items:
        if item.get("type") == "function_call" and item.get("name") == tool_name:
            return json.loads(item["arguments"])
    for item in items:
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "refusal":
                    raise RuntimeError(f"Astra refused: {part.get('refusal', '')}")
                if part.get("type") == "output_text":
                    return json.loads(part["text"])
    raise ValueError(f"No valid {tool_name} output in Astra response: {items}")


@dataclass
class Decision:
    """What to do next."""

    skill: str
    confidence: float | None = None
    note: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class Jev:
    """TypeSafe Jev through OpenRouter. Text state in, typed choice out."""

    model: str = "~typesafe/jev-latest"
    calls: int = 0
    seconds: float = 0.0
    cost: float = 0.0

    def choose(self, state: dict[str, Any], skills: dict[str, str], instructions: str) -> Decision:
        body = {
            "model": self.model,
            "state": json.dumps(state, indent=1),
            "questions": {
                "next_skill": {"type": "choice", "instructions": instructions, "criteria": skills}
            },
        }
        t0 = time.time()
        r = httpx.post(
            OPENROUTER_DECISIONS,
            json=body,
            timeout=60,
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        )
        r.raise_for_status()
        data = r.json()
        self.calls += 1
        self.seconds += time.time() - t0
        self.cost += float(data.get("usage", {}).get("cost", 0.0) or 0.0)
        ans = data["answers"]["next_skill"]
        return Decision(ans["choice"], ans.get("confidence"), raw=ans)


@dataclass
class Astra:
    """Multimodal Responses API decider (works with SharesAI proxy or OpenAI directly)."""

    model: str = "gpt-6-astra"
    effort: str = "low"
    endpoint: str = OPENAI_RESPONSES
    key: str = field(default="", repr=False)
    timeout: float = 150.0
    stream: bool = True
    retries: int = 4
    calls: int = 0
    seconds: float = 0.0
    history: list[str] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    total_tokens: int = 0

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "Astra":
        from dotenv import dotenv_values

        path = env_path or Path(__file__).resolve().parents[1] / ".env"
        values = {**(dotenv_values(path) if path.is_file() else {}), **os.environ}

        key = (values.get("ASTRA_API_KEY") or values.get("OPENAI_API_KEY") or "").strip()
        if not key:
            raise ValueError("Missing ASTRA_API_KEY (or OPENAI_API_KEY) in .env / environment.")

        base = (values.get("ASTRA_BASE_URL") or "").strip().rstrip("/")
        if base:
            endpoint = base if base.endswith("/responses") else base + "/responses"
            stream = True
        else:
            endpoint = OPENAI_RESPONSES
            stream = False

        raw_model = (values.get("ASTRA_MODEL") or "gpt-6-astra").strip()
        if raw_model.startswith("["):
            names = json.loads(raw_model)
            idx = int(values.get("ASTRA_MODEL_INDEX", "0"))
            model = str(names[idx]).strip()
        else:
            model = raw_model

        effort = (values.get("ASTRA_EFFORT") or "low").strip()
        timeout = float(values.get("ASTRA_TIMEOUT") or "150")
        return cls(model=model, effort=effort, endpoint=endpoint, key=key, timeout=timeout, stream=stream)

    def _call_tool(
        self,
        tool_name: str,
        schema: dict[str, Any],
        text: str,
        images: dict[str, npt.NDArray[np.uint8]],
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "input_text", "text": text}]
        for name, rgb in images.items():
            content.append({"type": "input_text", "text": name})
            content.append({"type": "input_image", "image_url": "data:image/png;base64," + _png_b64(rgb)})

        body: dict[str, Any] = {
            "model": self.model,
            "store": False,
            "stream": self.stream,
            "input": [{"role": "user", "content": content}],
        }
        if self.stream:
            body.update(
                tools=[{"type": "function", "name": tool_name, "parameters": schema, "strict": True}],
                tool_choice="required",
                parallel_tool_calls=False,
            )
        else:
            body["text"] = {"format": {"type": "json_schema", "name": tool_name, "schema": schema, "strict": True}}
        if self.effort:
            body["reasoning"] = {"effort": self.effort}

        key = self.key or os.environ["OPENAI_API_KEY"]
        last_exc: Exception | None = None
        for attempt in range(self.retries + 1):
            t0 = time.monotonic()
            self.calls += 1
            self.usage = {}
            try:
                resp = httpx.post(
                    self.endpoint,
                    json=body,
                    timeout=self.timeout,
                    headers={"Authorization": f"Bearer {key}"},
                )
                if resp.status_code >= 500 and attempt < self.retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                result = _parse_responses_body(resp)
                self.usage = result.get("usage") or {}
                self.total_tokens += int(self.usage.get("total_tokens") or 0)
                return _extract_tool_args(result, tool_name)
            except (httpx.TimeoutException, httpx.HTTPError, ValueError, RuntimeError) as exc:
                last_exc = exc
                if attempt < self.retries:
                    wait = 2.0 * (attempt + 1)
                    print(f"  [API 重试 {attempt + 1}/{self.retries}] {type(exc).__name__}: {str(exc)[:100]} ({wait:.0f}s 后重试)")
                    time.sleep(wait)
                    continue
                raise
            finally:
                self.seconds += time.monotonic() - t0
        raise RuntimeError(f"Astra request failed: {last_exc}")

    def select_target(
        self,
        prompt: str,
        candidates: list[str],
        rgb: npt.NDArray[np.uint8],
    ) -> tuple[str, str]:
        """Ask the VLM to identify the target object from the image (supports open-vocabulary objects)."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "target": {"type": "string"},
                "note": {"type": "string"},
            },
            "required": ["target", "note"],
        }
        text = (
            f"User request: {prompt}\n"
            "Look at the tabletop image and identify the single requested target object.\n"
            f"- If the requested object is one of the colored milk cartons {candidates}, "
            f"return its exact color name from {candidates}.\n"
            "- If the requested object is ANY OTHER visible object (e.g. a water bottle, cup, pen, box, snack), "
            "return a concise 1-2 word lowercase English phrase suitable for an object detector "
            "(e.g. 'water bottle', 'cup', 'pen').\n"
            "- Return 'none' ONLY if the requested object is not visible in the image at all.\n"
            "Give a short note."
        )
        data = self._call_tool("select_target", schema, text, {"scene": rgb})
        return str(data["target"]).strip().lower(), str(data["note"])

    def plan_tasks(
        self,
        prompt: str,
        candidates: list[str],
        rgb: npt.NDArray[np.uint8],
    ) -> tuple[list[dict[str, str]], str]:
        """Parse a single or multi-step natural language prompt into ordered pick-and-place subtasks."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "pick_target": {"type": "string"},
                            "place_target": {"type": "string"},
                        },
                        "required": ["pick_target", "place_target"],
                    },
                },
                "note": {"type": "string"},
            },
            "required": ["tasks", "note"],
        }
        text = (
            f"User request: {prompt}\n"
            "Look carefully at the tabletop image and break the request into an ordered list of "
            "pick-and-place subtasks (`tasks`).\n"
            "Label rules for `pick_target` and `place_target`:\n"
            f"- For colored milk cartons {candidates}, use the exact color name from {candidates}.\n"
            "- For the green tray/plate destination, use 'tray'.\n"
            "- For any other visible object (e.g., soda can, water bottle, cup, marker pen, screwdriver), "
            "use a concise 1-2 word lowercase English phrase suitable for Grounding DINO "
            "(e.g., 'soda can', 'water bottle', 'cup', 'marker pen').\n"
            "- If the user asks for multiple objects (e.g., 'first A then B' or 'both A and B'), "
            "output one subtask per object in the requested order.\n"
            "- If any requested target object or destination is NOT visible or the request contradicts "
            "what is on the table, return an empty list `tasks: []` and explain why in `note`.\n"
            "Give a short note."
        )
        data = self._call_tool("plan_tasks", schema, text, {"scene": rgb})
        tasks = [
            {
                "pick_target": str(item["pick_target"]).strip().lower(),
                "place_target": str(item["place_target"]).strip().lower(),
            }
            for item in (data.get("tasks") or [])
            if str(item.get("pick_target", "")).strip().lower() not in ("", "none")
        ]
        return tasks, str(data.get("note", ""))

    def verify_done(
        self,
        prompt: str,
        summary_text: str,
        rgb: npt.NDArray[np.uint8],
    ) -> tuple[bool, str]:
        """Final closed-loop visual check after local skill execution completes."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "done": {"type": "boolean"},
                "note": {"type": "string"},
            },
            "required": ["done", "note"],
        }
        text = (
            f"Original user request: {prompt}\n"
            f"Execution summary: {summary_text}\n"
            "Look at the final tabletop image after the robot retreated. "
            "Set `done` to true if the requested object(s) are now placed in/on the destination; "
            "set `done` to false if the task clearly failed or the object is still in its original spot. "
            "Give a brief note."
        )
        data = self._call_tool("verify_done", schema, text, {"scene": rgb})
        return bool(data["done"]), str(data.get("note", ""))

    def choose(
        self,
        state: dict[str, Any],
        skills: dict[str, str],
        instructions: str,
        images: dict[str, npt.NDArray[np.uint8]],
    ) -> Decision:
        """Choose the next skill from `skills` given current robot state and camera images."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "skill": {"type": "string", "enum": list(skills)},
                "note": {"type": "string"},
            },
            "required": ["skill", "note"],
        }
        text = (
            instructions
            + "\nChoose exactly one skill from `skills`. Return a short note.\n"
            + json.dumps({"skills": skills, "state": state, "history": self.history[-6:]}, ensure_ascii=False)
        )
        data = self._call_tool("select_skill", schema, text, images)
        skill = str(data["skill"])
        if skill not in skills:
            raise ValueError(f"Astra returned unknown skill {skill!r}")
        self.history.append(skill)
        return Decision(skill=skill, note=str(data.get("note", "")), raw=data)


def median_ms(values: list[float]) -> float:
    return float(np.median(values) * 1000) if values else float("nan")
