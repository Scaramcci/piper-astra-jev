"""Run the local Grounding DINO model on RGB images, without devices or network."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
from PIL import Image, ImageDraw

from piper_llm.perception import DINO_LOCAL, Detector, carton_colour


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("out/dino"))
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--carton", default="milk carton")
    parser.add_argument("--tray", default="green tray")
    args = parser.parse_args()
    if not (DINO_LOCAL / "model.safetensors").is_file():
        parser.error("Run bash scripts/download_dino.sh first")
    args.out.mkdir(parents=True, exist_ok=True)
    detector = Detector(threshold=args.threshold)
    prompts = [args.carton, args.tray]
    print(torch.cuda.get_device_name(), prompts)
    results = []
    for path in args.images:
        img = Image.open(path).convert("RGB")
        rgb = np.array(img)
        draw = ImageDraw.Draw(img)
        torch.cuda.synchronize()
        start = time.perf_counter()
        detections = detector.detect(rgb, prompts)
        torch.cuda.synchronize()
        elapsed = round((time.perf_counter() - start) * 1000, 1)
        boxes = []
        for d in sorted(detections, key=lambda item: item.centre[0]):
            name = carton_colour(rgb, d.box) if d.phrase == args.carton else "tray"
            score = round(d.score, 3)
            box = [round(v) for v in d.box]
            boxes.append(dict(label=name, score=score, xyxy=box))
            draw.rectangle(box, outline="lime", width=2)
            draw.text((box[0], max(0, box[1] - 14)), f"{name} {score:.2f}",
                      fill="white", stroke_width=2, stroke_fill="black")
        print(path.name, elapsed, boxes)
        img.save(args.out / f"{path.stem}-boxes.png")
        results.append(dict(image=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), ms=elapsed, detections=boxes))
    peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    print("Peak allocated MiB", peak)
    report = dict(prompts=prompts, threshold=args.threshold, peak_mib=peak, frames=results)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
