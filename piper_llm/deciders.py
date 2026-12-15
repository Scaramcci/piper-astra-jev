"""Two deciders: Jev (typed choice) and Astra (tool calls).

Jev answers a typed question with probabilities and a confidence value. Astra is
a general model: it sees the camera images and chooses a skill by name.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from dataclasses import dataclass, field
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

    def choose(self, state: dict[str, Any], skills: dict[str, str],
               instructions: str) -> Decision:
        body = {
            "model": self.model,
            "state": json.dumps(state, indent=1),
            "questions": {"next_skill": {"type": "choice", "instructions": instructions,
                                         "criteria": skills}},
        }
        t0 = time.time()
        r = httpx.post(OPENROUTER_DECISIONS, json=body, timeout=60,
                       headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
        r.raise_for_status()
        data = r.json()
        self.calls += 1
        self.seconds += time.time() - t0
        self.cost += float(data.get("usage", {}).get("cost", 0.0) or 0.0)
        ans = data["answers"]["next_skill"]
        return Decision(ans["choice"], ans.get("confidence"), raw=ans)


def parse_response(response: httpx.Response) -> dict:
    """Accept only a final Responses object, including streamed response.completed."""
    if not response.is_success:
        raise RuntimeError(f"Astra HTTP {response.status_code}")
    if response.text.lstrip().startswith("{"):
        result = response.json()
    else:
        result = None
        for line in response.text.splitlines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("type") in {"error", "response.failed", "response.incomplete"}:
                raise ValueError("Astra response failed or incomplete")
            if event.get("type") == "response.completed":
                if result is not None:
                    raise ValueError("Multiple completed responses")
                result = event.get("response")
    if not isinstance(result, dict) or result.get("status") != "completed" or result.get("error"):
        raise ValueError("No completed Astra response")
    return result


def parse_choice(result: dict, skills: dict, scene: bool) -> dict:
    items = [i for i in result.get("output", []) if i.get("type") != "reasoning"]
    if scene:
        # SharesAI may include commentary alongside the single tool call.
        if any(c.get("type") == "refusal" for i in items for c in i.get("content", [])):
            raise ValueError("Refusal")
        items = [i for i in items if i.get("type") != "message"]
    if len(items) != 1:
        raise ValueError("Expected exactly one output")
    item = items[0]
    if scene:
        if item.get("type") != "function_call" or item.get("name") != "select_skill":
            raise ValueError("Invalid tool")
        data = json.loads(item["arguments"])
        keys = {"skill", "note", "target", "layout"}
    else:
        if item.get("type") != "message" or len(item["content"]) != 1:
            raise ValueError("Expected structured message")
        part = item["content"][0]
        if part.get("type") != "output_text":
            raise ValueError("Missing output text")
        data = json.loads(part["text"])
        keys = {"skill", "note"}
    if (not isinstance(data, dict) or set(data) != keys or
            not all(isinstance(v, str) for v in data.values()) or data["skill"] not in skills):
        raise ValueError("Invalid decision")
    if scene and (data["target"] not in ("red", "yellow", "blue", "none")
                  or data["layout"] not in LAYOUTS):
        raise ValueError("Invalid target or layout")
    return data


LAYOUTS = ("RYB", "BYR", "RBY", "BRY", "YRB", "YBR", "unknown")


@dataclass
class Astra:
    """Responses client. No implicit retries or fallbacks to another provider."""
    model: str = "gpt-6-astra"
    effort: str = ""
    calls: int = 0
    seconds: float = 0.0
    history: list[str] = field(default_factory=list)
    endpoint: str = OPENAI_RESPONSES
    timeout: float = 60.0
    key: str = field(default="", repr=False)
    scene: bool = False
    usage: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, path=None):
        from pathlib import Path
        from dotenv import dotenv_values
        from urllib.parse import urlsplit

        values = {**dotenv_values(path or Path(__file__).resolve().parents[1] / ".env"), **os.environ}
        base = (values.get("ASTRA_BASE_URL") or "").rstrip("/")
        url = urlsplit(base)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ValueError("Invalid ASTRA_BASE_URL")
        key = values.get("ASTRA_API_KEY")
        model = (values.get("ASTRA_MODEL") or "").strip()
        names = json.loads(model) if model.startswith("[") else [model]
        idx = int(values.get("ASTRA_MODEL_INDEX", "0"))
        timeout = float(values.get("ASTRA_TIMEOUT", "150"))
        if (not key or not 0 < timeout <= 600 or not isinstance(names, list)
                or not 0 <= idx < len(names) or not isinstance(names[idx], str)
                or not names[idx].strip()):
            raise ValueError("Check ASTRA_API_KEY, ASTRA_MODEL, ASTRA_MODEL_INDEX and ASTRA_TIMEOUT")
        endpoint = base if base.endswith("/responses") else base + "/responses"
        return cls(model=names[idx].strip(), endpoint=endpoint, key=key, timeout=timeout,
                   effort=values.get("ASTRA_EFFORT", "low"), scene=True)

    def choose(self, state: dict[str, Any], skills: dict[str, str], instructions: str,
               images: dict[str, npt.NDArray[np.uint8]]) -> Decision:
        props = {"skill": {"type": "string", "enum": list(skills)}, "note": {"type": "string"}}
        if self.scene:
            props.update(target={"type": "string", "enum": ["red", "yellow", "blue", "none"]},
                         layout={"type": "string", "enum": list(LAYOUTS)})
            instructions += (
                "\nReport the initial left-to-right carton order as three initials R/Y/B "
                "(unknown if unclear). Use target=none and stop if missing, ambiguous or unsafe. "
                "Select one next skill. Keep the target fixed during the task. "
                "The initial scene is before any steps. Use the updated state for later steps. "
                "Give a short note.")
        schema = {"type": "object", "additionalProperties": False,
                  "properties": props, "required": list(props)}
        text = instructions + "\n" + json.dumps({"skills": skills, "state": state,
                "history": self.history[-6:]}, ensure_ascii=False)
        content = [{"type": "input_text", "text": text}]
        for name, rgb in images.items():
            content.extend([{"type": "input_text", "text": name},
                            {"type": "input_image", "image_url": "data:image/png;base64," + _png_b64(rgb)}])
        body = {"model": self.model, "store": False, "stream": self.scene,
                "input": [{"role": "user", "content": content}]}
        if self.scene:
            body.update(tools=[{"type": "function", "name": "select_skill",
                                "parameters": schema, "strict": True}],
                        tool_choice="required", parallel_tool_calls=False)
        else:
            body["text"] = {"format": {"type": "json_schema", "name": "decision",
                                       "schema": schema, "strict": True}}
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        key = self.key or os.environ["OPENAI_API_KEY"]
        start = time.monotonic()
        self.calls += 1
        self.usage = {}
        try:
            response = httpx.post(self.endpoint, json=body, timeout=self.timeout, follow_redirects=False,
                                  headers={"Authorization": f"Bearer {key}"})
            result = parse_response(response)
            self.usage = result.get("usage") or {}
            parsed = parse_choice(result, skills, self.scene)
        except httpx.TimeoutException:
            raise RuntimeError("Astra timeout") from None
        except httpx.HTTPError:
            raise RuntimeError("Astra connection failed") from None
        except json.JSONDecodeError:
            raise ValueError("Invalid JSON in Astra response") from None
        except (AttributeError, TypeError, KeyError):
            raise ValueError("Malformed or incomplete Astra decision") from None
        finally:
            self.seconds += time.monotonic() - start
        self.history.append(parsed["skill"])
        return Decision(parsed["skill"], note=parsed["note"], raw=parsed)


def median_ms(values: list[float]) -> float:
    return float(np.median(values) * 1000) if values else float("nan")
