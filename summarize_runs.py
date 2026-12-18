"""Summarize all real-robot runs into a Markdown/CSV table and 6-frame sequence strips.

Usage:
    .venv/bin/python -I summarize_runs.py
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "out" / "recordings"
OUT_MD = ROOT / "out" / "experiments_summary.md"
OUT_CSV = ROOT / "out" / "experiments.csv"

KEY_SKILLS = ("approach_target", "descend_to_target", "close_gripper", "lift", "lower_to_place", "done")


def make_sequence_image(run_dir: Path) -> Path | None:
    """Extract up to 6 keyframe panels from colour.mp4 using events.csv timestamps."""
    video_path = run_dir / "colour.mp4"
    frames_csv = run_dir / "frames.csv"
    events_csv = run_dir / "events.csv"
    if not (video_path.is_file() and frames_csv.is_file() and events_csv.is_file()):
        return None

    frame_times: list[tuple[int, float]] = []
    with frames_csv.open() as f:
        for row in csv.DictReader(f):
            frame_times.append((int(row["frame"]), float(row["t"])))
    if not frame_times:
        return None

    events: list[tuple[float, str]] = []
    with events_csv.open() as f:
        for row in csv.DictReader(f):
            events.append((float(row["t"]), row["note"]))

    picks: list[tuple[int, str]] = []
    for skill in KEY_SKILLS:
        match_i = next((i for i, (_, note) in enumerate(events) if skill in note), None)
        if match_i is not None:
            # Take frame near completion of the skill (just before next event, or end for done).
            if skill == "done":
                t_target = frame_times[-1][1]
            elif match_i + 1 < len(events):
                t_target = max(events[match_i][0], events[match_i + 1][0] - 0.3)
            else:
                t_target = events[match_i][0]
            idx = min(frame_times, key=lambda ft: abs(ft[1] - t_target))[0]
            picks.append((idx, skill))

    # Fallback: evenly spaced 6 frames if fewer than 3 key skills matched (e.g. stop/reject run).
    if len(picks) < 3:
        n = len(frame_times)
        step_ids = np.linspace(0, n - 1, min(6, n), dtype=int).tolist()
        picks = [(frame_times[i][0], f"t={frame_times[i][1]:.1f}s") for i in step_ids]

    cap = cv2.VideoCapture(str(video_path))
    panels: list[np.ndarray] = []
    try:
        for idx, label in picks[:6]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if not ok:
                continue
            tile = cv2.resize(bgr, (320, 240))
            cv2.rectangle(tile, (0, 212), (320, 240), (20, 20, 20), -1)
            cv2.putText(tile, label, (8, 231), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(tile)
    finally:
        cap.release()

    if not panels:
        return None
    strip = np.hstack(panels)
    out_path = run_dir / "sequence.jpg"
    cv2.imwrite(str(out_path), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def load_run_row(run_dir: Path) -> dict | None:
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        return None
    s = json.loads(summary_path.read_text())
    if s.get("mode") != "live":
        return None

    events = s.get("events") or []
    dec_times = [float(e["decision_s"]) for e in events if "decision_s" in e]
    med_dec = round(statistics.median(dec_times), 2) if dec_times else 0.0

    total_s = s.get("total_s")
    if total_s is None and (run_dir / "frames.csv").is_file():
        with (run_dir / "frames.csv").open() as f:
            rows = list(csv.DictReader(f))
            if rows:
                total_s = round(float(rows[-1]["t"]), 1)

    seq = make_sequence_image(run_dir)
    return {
        "run": run_dir.name,
        "exec_mode": s.get("exec_mode", "local" if s.get("model") == "local_rule" else "step"),
        "tag": s.get("tag", ""),
        "prompt": s.get("prompt", ""),
        "model": s.get("model", ""),
        "target": s.get("target") or (s.get("selection") or {}).get("target", ""),
        "status": s.get("status", ""),
        "steps": len(events),
        "recoveries": s.get("recoveries", 0),
        "median_decision_s": med_dec,
        "total_s": total_s if total_s is not None else "",
        "api_calls": s.get("api_calls", 0),
        "total_tokens": s.get("total_tokens", 0),
        "speed_percent": s.get("speed_percent", ""),
        "grasp_yaw_deg": s.get("grasp_yaw_deg", ""),
        "align_err_before_mm": s.get("align_err_before_mm", ""),
        "align_err_after_mm": s.get("align_err_after_mm", ""),
        "video": str(run_dir / "colour.mp4") if (run_dir / "colour.mp4").is_file() else "",
        "sequence": str(seq) if seq else "",
    }


def summarize_all() -> list[dict]:
    rows: list[dict] = []
    if RECORDINGS.is_dir():
        for d in sorted(RECORDINGS.iterdir()):
            if d.is_dir():
                row = load_run_row(d)
                if row is not None:
                    rows.append(row)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run", "exec_mode", "tag", "prompt", "model", "target", "status",
        "steps", "recoveries", "median_decision_s", "total_s", "api_calls",
        "total_tokens", "speed_percent", "grasp_yaw_deg",
        "align_err_before_mm", "align_err_after_mm", "video", "sequence",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Piper-X 实验汇总表",
        "",
        "| 编号 | 模式 | 标签 | 指令 (Prompt) | 目标 | 状态 | 步数 | 恢复 | API次数 | 总耗时(s) | Tokens | 序列图 |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        seq_md = f"`{Path(r['sequence']).relative_to(ROOT)}`" if r["sequence"] else "-"
        lines.append(
            f"| `{r['run']}` | `{r['exec_mode']}` | {r['tag'] or '-'} | {r['prompt']} | {r['target']} | "
            f"**{r['status']}** | {r['steps']} | {r['recoveries']} | {r['api_calls']} | {r['total_s']} | {r['total_tokens']} | {seq_md} |"
        )

    done_n = sum(1 for r in rows if r["status"] == "done")
    lines += ["", f"- 累计实机记录：**{len(rows)}** 轮，其中 `done`：**{done_n}** 轮。"]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    rows = summarize_all()
    print(f"已汇总 {len(rows)} 轮实机实验：")
    print(f"  - Markdown 表格: {OUT_MD}")
    print(f"  - CSV 数据表:    {OUT_CSV}")
    print()
    print(OUT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
