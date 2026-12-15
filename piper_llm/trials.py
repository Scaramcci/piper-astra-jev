"""Generate and summarize the 18 field trials separately from offline simulations."""
import argparse
import csv
from pathlib import Path

from .deciders import LAYOUTS

TRIALS = [(layout, colour) for layout in LAYOUTS[:-1] for colour in ("red", "yellow", "blue")]
FIELDS = ["layout", "target", "selected", "grasped", "placed", "video", "decisions", "failure"]


def prepare(path):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for row in TRIALS:
            writer.writerow([*row] + [""] * (len(FIELDS)-2))


def summarize(path):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if sorted((r["layout"],r["target"]) for r in rows) != sorted(TRIALS):
        raise ValueError("Missing or duplicate trial")
    counts = dict(completed=0, selected=0, grasped=0, placed=0)
    for r in rows:
        flags = [r[k] for k in ("selected","grasped","placed")]
        if flags == [""]*3:
            continue
        if any(x not in ("0","1") for x in flags) or flags != sorted(flags,reverse=True):
            raise ValueError(f"Check outcomes: {r['layout']} {r['target']}")
        counts["completed"] += 1
        for k in ("selected","grasped","placed"):
            counts[k] += int(r[k])
    return {**counts, "pending":len(TRIALS)-counts["completed"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["new","summary"])
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    if args.action == "new":
        prepare(args.file)
    print(summarize(args.file))
