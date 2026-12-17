"""Local perception: Grounding DINO (local FP32 weights) and optional SAM 3."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

DINO_LOCAL = Path(__file__).resolve().parents[1] / ".models" / "grounding-dino-tiny"
DINO_REPO = "IDEA-Research/grounding-dino-tiny"
SAM3_REPO = "facebook/sam3"  # gated model: needs HF_TOKEN
CARTON_COLOURS = ("red", "yellow", "blue")


@dataclass
class Detection:
    phrase: str
    score: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels
    mask: npt.NDArray[np.bool_] | None = None

    @property
    def centre(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.box
        return (x0 + x1) / 2.0, (y0 + y1) / 2.0


@dataclass
class Detector:
    """Open-vocabulary detector; loads local .models/grounding-dino-tiny when present."""

    backend: str = "dino"  # "dino" | "sam3"
    threshold: float = 0.25
    calls: int = 0
    seconds: float = 0.0
    model: Any = field(default=None, init=False, repr=False)
    proc: Any = field(default=None, init=False, repr=False)

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch

        if self.backend == "dino":
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            source = str(DINO_LOCAL) if DINO_LOCAL.is_dir() else DINO_REPO
            self.proc = AutoProcessor.from_pretrained(source, backend="torchvision")
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                source, dtype=torch.float32
            ).to("cuda").eval()
        else:
            from transformers import Sam3Model, Sam3Processor

            tok = os.environ.get("HF_TOKEN")
            self.proc = Sam3Processor.from_pretrained(SAM3_REPO, token=tok)
            self.model = Sam3Model.from_pretrained(
                SAM3_REPO, dtype=torch.bfloat16, token=tok
            ).to("cuda").eval()
        self._torch = torch

    def detect(self, rgb: npt.NDArray[np.uint8], phrases: list[str]) -> list[Detection]:
        self._load()
        t0 = time.time()
        img = Image.fromarray(rgb)
        if self.backend == "dino":
            out = self._dino(img, phrases)
        else:
            out = [d for p in phrases for d in self._sam3(img, p)]
        self.calls += 1
        self.seconds += time.time() - t0
        return out

    def _dino(self, img: Image.Image, phrases: list[str]) -> list[Detection]:
        torch = self._torch
        text = ". ".join(p.lower() for p in phrases) + "."
        inputs = self.proc(images=img, text=text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            raw = self.model(**inputs)
        res = self.proc.post_process_grounded_object_detection(
            raw,
            inputs["input_ids"],
            threshold=self.threshold,
            text_threshold=self.threshold,
            target_sizes=[(img.height, img.width)],
        )[0]
        labels = res.get("text_labels", res.get("labels", []))
        return [
            Detection(str(lbl), float(s), tuple(float(v) for v in b))
            for b, s, lbl in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels)
        ]

    def _sam3(self, img: Image.Image, phrase: str) -> list[Detection]:
        torch = self._torch
        inputs = self.proc(images=img, text=phrase, return_tensors="pt").to("cuda")
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            raw = self.model(**inputs)
        res = self.proc.post_process_instance_segmentation(
            raw,
            threshold=self.threshold,
            mask_threshold=0.5,
            target_sizes=[(img.height, img.width)],
        )[0]
        return [
            Detection(phrase, float(s), tuple(float(v) for v in b), m.astype(bool))
            for b, s, m in zip(
                res["boxes"].cpu().numpy(),
                res["scores"].cpu().numpy(),
                res["masks"].cpu().numpy(),
            )
        ]

    def best(self, rgb: npt.NDArray[np.uint8], phrase: str, max_px: int = 10000) -> Detection | None:
        """Highest-scoring detection for one phrase whose box fits inside max_px."""
        hits = self.detect(rgb, [phrase])
        hits = [d for d in hits if max(d.box[2] - d.box[0], d.box[3] - d.box[1]) <= max_px]
        return max(hits, key=lambda d: d.score) if hits else None


def carton_colour(rgb: npt.NDArray[np.uint8], box: tuple[float, float, float, float]) -> str:
    """Classify a detected drink carton box into red / yellow / blue / unknown via HSV."""
    import cv2

    left, top, right, bottom = np.rint(box).astype(int)
    crop = rgb[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)]
    if not crop.size:
        return "unknown"
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV))
    valid = (s > 70) & (v > 65)
    masks = {
        "red": (h < 10) | (h > 169),
        "yellow": (h >= 15) & (h <= 37),
        "blue": (h >= 90) & (h <= 135),
    }
    scores = {k: float(np.mean(mask & valid)) for k, mask in masks.items()}
    best, second, _ = sorted(scores, key=scores.get, reverse=True)
    return best if scores[best] > max(0.04, 1.4 * scores[second]) else "unknown"


class CartonDetector:
    """Wrapper over Detector that caches one DINO pass per frame for red/yellow/blue cartons + tray.

    Any phrase other than red/yellow/blue/tray falls back directly to Detector.best().
    """

    def __init__(self, detector: Detector, carton_phrase: str = "milk carton", tray_phrase: str = "green tray") -> None:
        self.detector = detector
        self.carton_phrase = carton_phrase
        self.tray_phrase = tray_phrase
        self._cached_rgb: Any = None
        self._hits: list[tuple[str, Detection]] = []

    def _run_once(self, rgb: npt.NDArray[np.uint8]) -> list[tuple[str, Detection]]:
        if self._cached_rgb is not rgb:
            self._cached_rgb = rgb
            raw = self.detector.detect(rgb, [self.carton_phrase, self.tray_phrase])
            hits: list[tuple[str, Detection]] = []
            for d in raw:
                if "tray" in d.phrase.lower():
                    hits.append(("tray", d))
                else:
                    hits.append((carton_colour(rgb, d.box), d))
            hits.sort(key=lambda pair: pair[1].score, reverse=True)
            self._hits = hits
        return self._hits

    def all_scene(self, rgb: npt.NDArray[np.uint8]) -> list[tuple[str, Detection]]:
        return list(self._run_once(rgb))

    def best(self, rgb: npt.NDArray[np.uint8], phrase: str, max_px: int = 10000) -> Detection | None:
        key = phrase.strip().lower()
        if key in (*CARTON_COLOURS, "tray"):
            for name, d in self._run_once(rgb):
                if name == key and max(d.box[2] - d.box[0], d.box[3] - d.box[1]) <= max_px:
                    return d
            return None
        return self.detector.best(rgb, phrase, max_px=max_px)


def cluster(points: list[Any], min_gap_m: float = 0.015) -> list[Any]:
    """Keep one point per cluster; detections of the same hole sit millimetres apart."""
    kept: list[Any] = []
    for p in points:
        if all(float(np.linalg.norm(np.asarray(p) - np.asarray(k))) > min_gap_m for k in kept):
            kept.append(p)
    return kept
