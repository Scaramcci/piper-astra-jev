"""Hand-eye calibration for Piper-X: fixed RealSense -> robot base frame.

Runs with the arm torque OFF (or in gravity-compensation/teach mode);
the arm is moved by hand and nothing is commanded.

Steps:
1. Put 6-8 small tape crosses on the table (putting 2 of them on a box/block
   for height variation improves Z accuracy). Keep the arm out of view and
   press Enter. Click every marker centre in the window, then press Enter
   (u = undo, Esc = abort).
2. For each highlighted marker, move the arm by hand so the CLOSED fingertips
   touch the marker centre, hold still, and press Enter (s = skip).
3. Kabsch SVD fits camera->base transform (with joint_offsets=0, since Piper-X
   URDF FK matches firmware feedback to ~1.2 mm). Markers with residual > 8 mm
   can be re-touched. Writes `calibration.local.json`.

Usage:
    .venv/bin/python -I calibrate.py
    .venv/bin/python -I calibrate.py --tip-mm 140
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from piper_llm.arm import Arm
from piper_llm.camera import RealSense, save_calibration
from piper_llm.config import (
    CALIB,
    FIXED_CAMERA_SERIAL,
    PIPERX_TCP_M,
    PIPERX_TIP_OFFSET_M,
    ArmConfig,
)
from piper_llm.kinematics import Kinematics

OUT = Path(__file__).resolve().parent / "out"
WINDOW = "Piper-X Hand-Eye Calibration"
GOOD_M = 0.008  # accept automatically when max residual <= 8 mm
RETOUCH_M = 0.007  # offer re-touch for markers above 7 mm


def fit_transform(cam_points: np.ndarray, base_points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares rigid transform (Kabsch SVD) from camera points to base points."""
    c_mean, b_mean = cam_points.mean(0), base_points.mean(0)
    h = (cam_points - c_mean).T @ (base_points - b_mean)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, b_mean - rot @ c_mean


def fit(records: list[dict], kin: Kinematics) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit camera->base rigid transform using Piper-X FK fingertip positions."""
    cam = np.array([r["cam"] for r in records], dtype=np.float64)
    base = np.array(
        [kin.tool_point(np.asarray(r["joints"], dtype=np.float64), kin.tip_offset_m) for r in records],
        dtype=np.float64,
    )
    rot, pos = fit_transform(cam, base)
    res = np.linalg.norm(cam @ rot.T + pos - base, axis=1)
    for rec, b, r in zip(records, base, res):
        rec["base"] = b.tolist()
        rec["residual_m"] = float(r)
    return rot, pos, res


def draw(
    bgr: np.ndarray,
    clicks: list[tuple[int, int]],
    current: int = -1,
    done: set[int] = frozenset(),
    labels: dict[int, str] | None = None,
    banner: str = "",
) -> np.ndarray:
    labels = labels or {}
    view = bgr.copy()
    for i, (x, y) in enumerate(clicks):
        colour = (0, 220, 0) if i == current else (160, 160, 160) if i in done else (0, 0, 255)
        cv2.circle(view, (x, y), 10 if i == current else 6, colour, 2)
        cv2.putText(
            view,
            f"{i + 1}{labels.get(i, '')}",
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            colour,
            2,
        )
    if banner:
        cv2.rectangle(view, (0, 0), (view.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(view, banner, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return view


def click_markers(bgr: np.ndarray) -> list[tuple[int, int]]:
    clicks: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        view = draw(bgr, clicks, banner="Click marker centres -> Enter finish (u undo, Esc abort)")
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10):
            break
        if key == ord("u") and clicks:
            clicks.pop()
        if key == 27:
            clicks.clear()
            break
    cv2.imwrite(str(OUT / "calibration_markers.jpg"), view)
    return clicks


def wait_touch(
    bgr: np.ndarray,
    clicks: list[tuple[int, int]],
    current: int,
    done: set[int],
    labels: dict[int, str] | None = None,
    what: str = "Touch",
) -> str:
    banner = f"{what} marker {current + 1} with closed fingertips -> Enter (s skip, Esc stop)"
    while True:
        cv2.imshow(WINDOW, draw(bgr, clicks, current, done, labels, banner))
        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10):
            return "ok"
        if key == ord("s"):
            return "skip"
        if key == 27:
            return "abort"


def read_joints(arm: Arm, seconds: float = 0.5) -> np.ndarray:
    """Average joint feedback over a short hold; retry automatically if arm moved."""
    samples = []
    end = time.time() + seconds
    while time.time() < end:
        samples.append(arm.joints())
        time.sleep(0.05)
    q = np.array(samples, dtype=np.float64)
    spread = float(np.degrees(q.max(0) - q.min(0)).max())
    if spread > 0.6:
        print(f"  arm moved {spread:.1f} deg while sampling; hold still...")
        return read_joints(arm, seconds)
    return q.mean(0)


def sample_median_depth(cam: RealSense, frames: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Capture multiple depth frames and take per-pixel valid median to suppress D455 noise."""
    rgbs, depths = [], []
    for _ in range(frames):
        rgb, depth = cam.frames()
        rgbs.append(rgb)
        depths.append(depth)
    stack = np.stack(depths, axis=0)
    valid = (stack > 0.05) & (stack < 3.0)
    cleaned = np.where(valid, stack, np.nan)
    med = np.nanmedian(cleaned, axis=0)
    med = np.where(np.isfinite(med), med, 0.0).astype(np.float32)
    return rgbs[-1], med


def main() -> None:
    parser = argparse.ArgumentParser(description="Piper-X hand-eye calibration (touch markers with fingertips).")
    parser.add_argument("--can", default="", help="Follower CAN port (default: auto-detect by USB serial)")
    parser.add_argument("--camera", default=FIXED_CAMERA_SERIAL, help="Fixed RealSense serial")
    parser.add_argument(
        "--tip-mm",
        type=float,
        default=(PIPERX_TCP_M + PIPERX_TIP_OFFSET_M) * 1000.0,
        help="Distance (mm) from link6 origin to closed fingertips (CAD default: 140 mm; flange face + 105 mm)",
    )
    parser.add_argument(
        "--tcp-mm",
        type=float,
        default=None,
        help="Distance (mm) from link6 origin to finger pad centre (default: tip-mm - 15 mm)",
    )
    parser.add_argument("--out", type=Path, default=CALIB, help="Output calibration JSON path")
    parser.add_argument(
        "--disable",
        action="store_true",
        help="Disable arm torque via CAN before calibration (HOLD THE ARM FIRST!)",
    )
    args = parser.parse_args()

    tip_mm = float(args.tip_mm)
    tcp_mm = float(args.tcp_mm) if args.tcp_mm is not None else (tip_mm - 15.0)
    tip_offset_m = (tip_mm - tcp_mm) / 1000.0

    OUT.mkdir(exist_ok=True)
    arm = Arm(ArmConfig(can_port=args.can), enable=False, calib_path=args.out)
    print(f"Connected to Piper-X on {arm.can_port} | tip={tip_mm:.1f} mm, tcp={tcp_mm:.1f} mm")

    if arm.is_enabled():
        if args.disable:
            input("⚠️  请先用手稳稳托住机械臂！确认托住后按 Enter 失能电机...")
            arm.disable()
            time.sleep(0.5)
        else:
            arm.close(disable=False)
            raise SystemExit(
                "机械臂当前处于使能状态，无法手动拖动。\n"
                "请先用重力补偿/急停让从臂可手动移动，或者用手托住从臂后加上 `--disable` 重新运行：\n"
                f"  .venv/bin/python -I calibrate.py --tip-mm {tip_mm:.0f} --disable"
            )

    kin = Kinematics("piper_x", tcp_m=tcp_mm / 1000.0, tip_offset_m=tip_offset_m)
    cam = RealSense(640, 480, 30, serial=args.camera)
    try:
        input("把机械臂移出相机视野，放好 6~8 个标记点（建议其中 2 个垫高），然后按 Enter 拍照...")
        rgb, depth = sample_median_depth(cam, frames=15)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        clicks = click_markers(bgr)
        if len(clicks) < 4:
            raise SystemExit("至少需要 4 个标记点（推荐 6~8 个）。")

        records: dict[int, dict] = {}
        done: set[int] = set()
        for i, (px, py) in enumerate(clicks):
            patch = depth[max(0, py - 2) : py + 3, max(0, px - 2) : px + 3]
            valid = patch[(patch > 0.05) & (patch < 3.0)]
            if valid.size == 0:
                print(f"marker {i + 1}: ({px}, {py}) 处无有效深度，已跳过")
                continue
            z = float(np.median(valid))
            print(f"marker {i + 1}/{len(clicks)}: pixel=({px}, {py}), depth={z:.3f} m")
            answer = wait_touch(bgr, clicks, i, done)
            if answer == "abort":
                raise SystemExit("已取消标定。")
            if answer == "skip":
                print("  skipped")
                continue
            q = read_joints(arm)
            tip_xyz = kin.tool_point(q, kin.tip_offset_m)
            records[i] = {
                "marker": i + 1,
                "pixel": [px, py],
                "cam": [(px - cam.cx) * z / cam.fx, (py - cam.cy) * z / cam.fy, z],
                "joints": q.tolist(),
            }
            print(f"  fingertips base xyz = {np.round(tip_xyz, 4).tolist()} m")
            done.add(i)

        if len(records) < 4:
            raise SystemExit("有效碰点数不足 4 个，请重新标定。")

        while True:
            order = sorted(records)
            recs = [records[i] for i in order]
            rot, pos, res = fit(recs, kin)
            med_mm, max_mm = 1000.0 * float(np.median(res)), 1000.0 * float(res.max())
            print(f"残差: median={med_mm:.1f} mm, max={max_mm:.1f} mm | 相机位置(base): {np.round(pos, 3).tolist()} m")
            labels = {i: f":{1000 * r:.0f}mm" for i, r in zip(order, res)}
            bad = [i for i, r in sorted(zip(order, res), key=lambda t: -t[1]) if r > RETOUCH_M]
            if res.max() <= GOOD_M or not bad:
                break
            print(f"误差较大的点: {[i + 1 for i in bad]}（可重碰，或按 Esc 直接保存当前结果）")
            stop = False
            for i in bad:
                answer = wait_touch(bgr, clicks, i, done - {i}, labels, what="Re-touch")
                if answer == "abort":
                    stop = True
                    break
                if answer == "ok":
                    records[i]["joints"] = read_joints(arm).tolist()
            if stop:
                break

        if res.max() > 0.012:
            print("⚠️  最大残差超过 12 mm，建议检查 --tip-mm 或重采标记点。")

        save_calibration(
            rot,
            pos,
            joint_offsets=(0.0,) * 6,
            path=args.out,
            arm_type="piper_x",
            camera_serial=cam.serial,
            resolution=[cam.width, cam.height],
            tip_mm=tip_mm,
            tcp_mm=tcp_mm,
            median_residual_mm=round(med_mm, 2),
            max_residual_mm=round(max_mm, 2),
        )
        (OUT / "calibration_points.json").write_text(json.dumps(recs, indent=2) + "\n")
        print(f"✅ 已保存标定到 {args.out}（详细点对在 out/calibration_points.json）")
    finally:
        cv2.destroyAllWindows()
        cam.close()
        arm.close(disable=False)


if __name__ == "__main__":
    main()
