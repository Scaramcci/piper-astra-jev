"""Read-only hardware, calibration, perception, IK, and optional API check.

NEVER enables motors or sends motion commands. Saves an annotated preview
to `out/check_setup.jpg` so you can visually verify detection and 3D projection.

Usage:
    .venv/bin/python -I check_setup.py
    .venv/bin/python -I check_setup.py --test-api
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from piper_llm.arm import Arm
from piper_llm.camera import Frame, RealSense
from piper_llm.config import (
    CALIB,
    FIXED_CAMERA_SERIAL,
    PIPERX_TCP_M,
    ArmConfig,
    SafetyLimits,
    SceneConfig,
    load_calibration,
)
from piper_llm.deciders import Astra
from piper_llm.kinematics import Kinematics
from piper_llm.perception import CartonDetector, Detector
from piper_llm.safety import Governor
from piper_llm.skills import Runner, plan_grasp

OUT = Path(__file__).resolve().parent / "out"


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Piper-X setup & dry-run checker.")
    parser.add_argument("--can", default="", help="Follower CAN port (default: auto-detect)")
    parser.add_argument("--camera", default=FIXED_CAMERA_SERIAL, help="Fixed RealSense serial")
    parser.add_argument("--calib", type=Path, default=CALIB, help="Calibration JSON path")
    parser.add_argument("--tcp-mm", type=float, default=None, help="Override TCP (mm)")
    parser.add_argument("--test-api", action="store_true", help="Send 1 live image to Astra API")
    parser.add_argument("--model", default="", help="Override API model name (e.g. gpt-6.2-sol)")
    parser.add_argument("--prompt", default="把黄色饮料盒竖直放入绿色托盘。", help="Prompt for --test-api")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    calib_data = load_calibration(args.calib) if args.calib.is_file() else None
    tcp_m = (
        args.tcp_mm / 1000.0
        if args.tcp_mm is not None
        else (calib_data["tcp_mm"] / 1000.0 if calib_data and "tcp_mm" in calib_data else PIPERX_TCP_M)
    )

    print("=== 1. Piper-X CAN & 运动学检查 (只读) ===")
    kin = Kinematics("piper_x", tcp_m=tcp_m)
    arm = Arm(ArmConfig(can_port=args.can), enable=False, calib_path=args.calib)
    try:
        q = arm.joints()
        pose = kin.tool_pose(q)
        print(f"CAN 接口: {arm.can_port} | 使能: {arm.is_enabled()} | 故障: {arm.status_error()}")
        print(f"关节(deg): {np.round(np.degrees(q), 2).tolist()}")
        print(f"夹爪开度: {arm.gripper_width_m() * 1000:.1f} mm ({arm.gripper():.2f} / {arm.gripper_max_m * 1000:.0f} mm)")
        print(f"当前工具位姿(base): xyz={np.round(pose[:3], 3).tolist()} m, yaw={np.degrees(pose[3]):.1f} deg (tcp={tcp_m * 1000:.1f} mm)")

        print("\n=== 2. 固定 RealSense D455 & 本地 DINO 检查 ===")
        with RealSense(640, 480, 30, serial=args.camera) as cam:
            rgb, depth = cam.frames()
            cov = float(np.mean((depth > 0.05) & (depth < 3.0)))
            print(f"相机 {cam.serial}: {rgb.shape[1]}x{rgb.shape[0]}, 有效深度占比 {cov * 100:.1f}%")

            detector = CartonDetector(Detector(backend="dino"))
            hits = detector.all_scene(rgb)
            print(f"检测到 {len(hits)} 个目标:")
            for name, d in hits:
                print(f"  - {name:7s} score={d.score:.3f} box={[round(v) for v in d.box]} centre={[round(v) for v in d.centre]}")

            vis = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for name, d in hits:
                x0, y0, x1, y1 = [int(round(v)) for v in d.box]
                color = {"red": (40, 40, 230), "yellow": (0, 210, 230), "blue": (230, 120, 40), "tray": (40, 200, 40)}.get(
                    name, (200, 200, 200)
                )
                cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
                cv2.putText(vis, f"{name} {d.score:.2f}", (x0, max(16, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            print("\n=== 3. 手眼标定 & Piper-X IK 可达性核验 ===")
            if calib_data is None:
                print(f"⚠️  未找到本机标定文件: {args.calib}")
                print("   请先运行: .venv/bin/python -I calibrate.py")
            else:
                frame = Frame(cam, args.calib)
                scene = SceneConfig()
                gov = Governor(SafetyLimits())
                runner = Runner(arm=arm, kin=kin, gov=gov, scene=scene)
                seed = np.asarray(arm.cfg.home_joints, dtype=np.float64)

                tray_det = detector.best(rgb, "tray", max_px=scene.place_max_px)
                tray_xyz = frame.ray_to_z(*tray_det.centre, scene.fixed_tray_z) if tray_det else None
                if tray_xyz is not None:
                    print(f"绿盘中心(射线交平面 Z={scene.fixed_tray_z*1000:.0f}mm): {np.round(tray_xyz, 3).tolist()} m")
                    tx, ty = frame.to_pixel(tray_xyz)
                    cv2.drawMarker(vis, (int(round(tx)), int(round(ty))), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
                else:
                    print("⚠️  未检测到绿色托盘或射线无交点")

                for colour in ("red", "yellow", "blue"):
                    det = detector.best(rgb, colour, max_px=scene.target_max_px)
                    if det is None:
                        continue
                    plan = plan_grasp(det, rgb, depth, frame, scene, detector)
                    if plan is None:
                        print(f"  {colour}: 无法计算抓取点（深度缺失或高于 target_max_z）")
                        continue
                    grasp_xyz, yaw = plan
                    gx, gy = frame.to_pixel(grasp_xyz)
                    cv2.circle(vis, (int(round(gx)), int(round(gy))), 6, (255, 255, 255), -1)
                    cv2.circle(vis, (int(round(gx)), int(round(gy))), 8, (0, 0, 0), 2)

                    spots = [
                        ("approach", np.array([grasp_xyz[0], grasp_xyz[1], scene.approach_z])),
                        ("grasp", grasp_xyz),
                    ]
                    if tray_xyz is not None:
                        spots += [
                            ("over_tray", np.array([tray_xyz[0], tray_xyz[1], scene.approach_z])),
                            ("release", np.array([tray_xyz[0], tray_xyz[1], scene.place_z])),
                        ]
                    status_parts = []
                    for label, pt in spots:
                        ok_ws, why_ws = gov.check_target(label, pt)
                        runner._lean = 0.0
                        ryaw = runner.reachable_yaw(pt, yaw, seed)
                        q_sol, err = runner.solve(pt, ryaw, seed)
                        ok_ik = err <= 0.003 and bool(np.all(q_sol >= kin.joint_low) and np.all(q_sol <= kin.joint_high))
                        tag = "OK" if (ok_ws and ok_ik) else f"FAIL({why_ws or f'err={err*1000:.1f}mm'})"
                        status_parts.append(f"{label}:{tag}")
                    print(f"  {colour:6s} grasp={np.round(grasp_xyz, 3).tolist()} m | " + ", ".join(status_parts))

            preview_path = OUT / "check_setup.jpg"
            cv2.imwrite(str(preview_path), vis)
            print(f"\n已保存可视化复核图: {preview_path}")

            if args.test_api:
                print("\n=== 4. Astra API 实测 ===")
                astra = Astra.from_env()
                if args.model:
                    astra.model = args.model
                target, note = astra.select_target(args.prompt, ["red", "yellow", "blue"], rgb)
                print(f"模型: {astra.model} | 选物: {target} | 说明: {note} | tokens: {astra.total_tokens} | 用时: {astra.seconds:.1f}s")
    finally:
        arm.close(disable=False)


if __name__ == "__main__":
    main()
