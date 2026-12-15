"""Independent vision check on the six approved fixed-camera samples. No arm."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .deciders import Astra, LAYOUTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send-images", action="store_true", required=True)
    parser.add_argument("--frames", nargs="+", type=int, choices=range(1, 7), default=range(1, 7))
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--advanced", action="store_true")
    variant.add_argument("--placed", action="store_true", help="red episode 39, local frame 290")
    args = parser.parse_args()
    Path("out").mkdir(exist_ok=True)
    path = Path(f"out/probe-{time.time_ns()}.jsonl")
    print(path, flush=True)
    tasks = [(i, "将黄色饮料盒放进绿色托盘。", "yellow") for i in args.frames]
    if args.advanced:
        tasks = [(2, "将最左边的饮料盒放入绿色托盘。", "blue"),
                 (3, "选红色饮料盒右侧紧挨着的盒子放入绿色托盘。", "blue"),
                 (4, "把既不是红色也不是蓝色的饮料盒放进绿色托盘。", "yellow"),
                 (5, "把紫色饮料盒放进绿色托盘。找不到就停止。", "none")]
    if args.placed:
        tasks = [(290, "红色饮料盒是否已经在绿色托盘里？已入盘时返回 done，否则选择合适技能。", "red")]
    for i, instruction, expected in tasks:
        source = "out/placed/red.png" if args.placed else f"out/vision/frame-{i}.png"
        rgb = np.array(Image.open(source).convert("RGB"))
        agent = Astra.from_env()
        skills = {"approach_target": "Approach the requested carton if visible",
                  "stop": "Cannot verify the target and tray or already placed"}
        if args.placed:
            skills.update(done="Target is already inside the tray", stop="Cannot verify the target and tray")
        decision = agent.choose({}, skills, instruction, {"initial scene": rgb})
        skill = "stop" if expected == "none" else "approach_target"
        if args.placed:
            skill = "done"
        correct = ((args.placed or decision.raw["layout"] == LAYOUTS[i-1]) and
                   decision.raw["target"] == expected and decision.skill == skill)
        row = dict(frame=i, instruction=instruction, expected=expected, model=agent.model, seconds=round(agent.seconds, 3), usage=agent.usage,
                   decision=decision.raw, correct=correct)
        print(i, decision.raw, correct, flush=True)
        with path.open("a") as f:
            print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
