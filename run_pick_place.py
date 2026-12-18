"""Multimodal LLM pick-and-place on the real Piper-X follower arm.

Supports three execution modes on the exact same kinematics, perception, and Governor stack:
- `--mode hybrid`: VLM plans single/multi-step subtasks on frame 0 -> local state machine
  executes at zero API latency (with automatic missed-grasp closed-loop recovery) -> VLM
  visually verifies completion at the end (2 API calls total vs ~10 in step mode).
- `--mode step`: Upstream-style step-by-step VLM skill selection every step (baseline).
- `--mode local` (or `--local`): Pure local rule decider (0 API calls; requires `--target`).

Usage:
    # Hybrid fast mode (single or multi-step):
    .venv/bin/python -I run_pick_place.py --mode hybrid --prompt "把黄色饮料盒竖直放入绿色托盘。"
    .venv/bin/python -I run_pick_place.py --mode hybrid --prompt "先把红色饮料盒放进绿色托盘，再把蓝色饮料盒也放进绿色托盘。"

    # Step-by-step baseline:
    .venv/bin/python -I run_pick_place.py --mode step --prompt "把黄色饮料盒竖直放入绿色托盘。"
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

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
from piper_llm.deciders import Astra, Decision
from piper_llm.kinematics import Kinematics
from piper_llm.perception import CARTON_COLOURS, CartonDetector, Detector
from piper_llm.record import Recorder
from piper_llm.safety import Governor
from piper_llm.skills import PICK_PLACE_SKILLS, Runner
from piper_llm.task import PickPlace

SKILLS = {
    **PICK_PLACE_SKILLS,
    "align_over_place": "Hover above the base object and visually align the held object before slow lowering. Only when stacking is true, object_held is true, over_place_target is true and aligned is false.",
    "stop": "Abort the task safely without another motion.",
}
ASTRA_SEES = (
    "tool_xyz",
    "tool_z",
    "over_target",
    "over_place_target",
    "at_grasp_height",
    "at_carry_height",
    "at_release_height",
    "at_clear_height",
    "gripper_closed",
    "object_held",
    "object_placed",
    "fingers_jammed",
    "stacking",
    "aligned",
    "need_replan",
    "missed_grasps",
    "task_complete",
)
# Non-overlapping slots inside the 184 mm green tray for multi-object runs.
MULTI_TRAY_SLOTS = ((0.0, 0.038), (0.0, -0.038), (0.035, 0.0))


def _rule_skill(state: dict) -> str:
    """Deterministic skill state machine used by `--mode hybrid` and `--mode local`."""
    if state.get("task_complete"):
        return "done"
    if state.get("need_replan"):
        return "retreat"
    if state.get("object_placed"):
        return "retreat"
    if state.get("object_held"):
        if not state.get("over_place_target"):
            return "move_over_place" if state.get("at_carry_height") else "lift"
        if state.get("stacking") and not state.get("aligned"):
            return "align_over_place"
        return "open_gripper" if state.get("at_release_height") else "lower_to_place"
    if state.get("gripper_closed"):
        return "open_gripper"
    if not state.get("over_target"):
        return "approach_target"
    return "close_gripper" if state.get("at_grasp_height") else "descend_to_target"


CUP_WORDS = ("cup", "mug", "glass", "tumbler", "beaker")


def _is_cup(label: str) -> bool:
    low = label.lower()
    return any(w in low for w in CUP_WORDS)


def _make_scene(
    pick_target: str,
    place_target: str,
    yaw_rad: float,
    *,
    stacking: bool = False,
    cup_insert: bool = False,
    cup_height_m: float = 0.084,
) -> SceneConfig:
    is_carton = pick_target.lower() in CARTON_COLOURS
    if stacking:
        return SceneConfig(
            target=pick_target,
            place_target=place_target,
            grasp_yaw=yaw_rad,
            fixed_grasp_z=0.052 if is_carton else None,
            grasp_depth_push_m=0.018 if is_carton else 0.025,
            place_floor_z=0.103,  # top face of 102 mm base carton on Z=+0.001 m table
            place_rim_z=0.103,
            place_z=0.158,
            approach_z=0.17,
        )
    if cup_insert:
        rim_z = 0.001 + float(cup_height_m)  # table Z=+0.001 m + measured cup height (84 mm -> 0.085 m)
        return SceneConfig(
            target=pick_target,
            place_target=place_target,
            grasp_yaw=yaw_rad,
            # Grasp tall cans/bottles slightly higher (~100-115 mm) so bottom enters cup deeply while jaws stay above rim.
            fixed_grasp_z=0.052 if is_carton else None,
            grasp_depth_push_m=0.018 if is_carton else 0.026,
            place_floor_z=0.006,  # table + ~5 mm cup base
            place_rim_z=rim_z,
            place_z=rim_z + 0.035,
            approach_z=0.19,
        )
    return SceneConfig(
        target=pick_target,
        place_target=place_target,
        grasp_yaw=yaw_rad,
        fixed_grasp_z=0.052 if is_carton else None,
        grasp_depth_push_m=0.018 if is_carton else 0.025,
    )


def _execute_subtask(
    *,
    subtask_idx: int,
    pick_target: str,
    place_target: str,
    place_offset_xy: tuple[float, float],
    stacking: bool,
    cup_insert: bool,
    cup_height_m: float,
    run_dir: Path,
    prompt: str,
    mode: str,
    yaw_rad: float,
    max_steps: int,
    dry_run: bool,
    cam: RealSense,
    arm: Arm,
    kin: Kinematics,
    detector: CartonDetector,
    frame: Frame,
    gov: Governor,
    astra: Astra | None,
    rec: Recorder | None,
    summary: dict,
) -> tuple[str, int]:
    """Run one pick-and-place subtask; returns (status, recoveries_count)."""
    scene = _make_scene(
        pick_target,
        place_target,
        yaw_rad,
        stacking=stacking,
        cup_insert=cup_insert,
        cup_height_m=cup_height_m,
    )
    runner = Runner(arm=arm, kin=kin, gov=gov, scene=scene)
    task = PickPlace(
        scene=scene,
        detector=detector,
        frame=frame,
        runner=runner,
        release_gap=0.0,
        place_offset_xy=place_offset_xy,
        stacking=stacking,
        cup_insert=cup_insert,
    )

    instructions = (
        f"A Piper-X robot arm must complete the task: {prompt}\n"
        f"The selected target object is '{pick_target}', and the destination is '{place_target}'. "
        "Keep the object upright. Pick the next skill from what you see and the state: "
        "approach_target -> descend_to_target -> close_gripper -> lift -> "
        "move_over_place -> lower_to_place -> open_gripper -> retreat -> done. "
        "If gripper_closed is true and object_held is false, open_gripper then retreat to replan. "
        "Use 'stop' only if the task cannot be completed safely."
    )

    gov.reset()
    consecutive_stops = 0
    missing_frames = 0

    for local_step in range(max_steps):
        rgb, depth = cam.frames()
        pose = kin.tool_pose(arm.joints())
        state = task.observe(rgb, depth, pose, arm)
        if task.problem:
            print(f"⛔ 规划检查未通过: {task.problem}")
            if rec:
                rec.note("problem: " + task.problem[:70])
            summary["problem"] = task.problem
            return "plan_problem", task.recoveries

        # If target not yet visible (e.g. 1-frame detector miss), retry briefly before deciding.
        if (
            not state["object_held"]
            and not state["object_placed"]
            and not state["gripper_closed"]
            and not state["need_replan"]
            and state["target_xy"] is None
        ):
            missing_frames += 1
            if missing_frames <= 3:
                time.sleep(0.25)
                continue
            print(f"⛔ 连续未能检测到目标 '{pick_target}'")
            return "target_not_found", task.recoveries
        missing_frames = 0

        view = {k: state[k] for k in ASTRA_SEES}
        view["gripper_open"] = round(arm.gripper(), 2)
        view["task"] = prompt
        view["target"] = pick_target
        view["place_target"] = place_target

        t0 = time.monotonic()
        if mode == "step" and astra is not None:
            d = astra.choose(view, SKILLS, instructions, {"scene": rgb})
            usage = dict(astra.usage)
        else:
            skill = _rule_skill(state)
            note = f"{mode}_recovery" if state["need_replan"] else f"{mode}_local"
            d = Decision(skill=skill, note=note)
            usage = {}
        dt = time.monotonic() - t0

        step_num = len(summary["events"]) + 1
        tag_prefix = f"[#{subtask_idx + 1} {step_num:02d}]"
        print(f"{tag_prefix} {d.skill} ({dt:.2f}s) - {d.note}")
        if rec:
            rec.note(f"{step_num} {d.skill}")

        event = {
            "step": step_num,
            "subtask": subtask_idx + 1,
            "pick_target": pick_target,
            "place_target": place_target,
            "skill": d.skill,
            "note": d.note,
            "decision_s": round(dt, 3),
            "state": view,
            "usage": usage,
        }
        summary["events"].append(event)

        if d.skill == "stop":
            event["outcome"] = "stop"
            return "stopped_by_model", task.recoveries

        ok, why = gov.check_precondition(d.skill, state)
        if not ok:
            print(f"   ↳ 安全层拒绝: {why}")
            event["outcome"], event["reason"] = "refused", why
            if rec:
                rec.note(f"refused {d.skill}")
            continue

        if d.skill == "done":
            event["outcome"] = "done"
            return "done", task.recoveries

        target_xyz, yaw, grip = task.target(d.skill, pose)
        if target_xyz is None:
            print(f"   ↳ 无目标点: {d.skill}")
            event["outcome"] = "no_target"
            continue

        event["target_xyz"] = np.round(target_xyz, 4).tolist()
        event["yaw_rad"] = round(float(yaw), 4)
        event["grip"] = float(grip)

        if dry_run:
            print(
                f"   ↳ [DRY-RUN] 计划移动至 xyz={event['target_xyz']} m, "
                f"yaw={math.degrees(yaw):.1f} deg, grip={grip:.2f}"
            )
            event["outcome"] = "dry_run_ok"
            return "dry_run_ok", task.recoveries

        if d.skill == "align_over_place":
            reached, why, align_metrics = task.run_visual_align(cam, runner, arm, save_dir=run_dir)
            event["align"] = align_metrics
            if align_metrics.get("before_mm") is not None:
                summary["align_err_before_mm"] = align_metrics["before_mm"]
            if align_metrics.get("after_mm") is not None:
                summary["align_err_after_mm"] = align_metrics["after_mm"]
            summary["align_metrics"] = align_metrics
        elif d.skill == "lower_to_place" and (stacking or cup_insert):
            # Slow minimum-jerk vertical glide with lag protection for stacking or cup insertion.
            reached, why = runner.glide("lower_to_place", target_xyz, yaw, grip, speed=0.015, max_dev=0.025)
            if not reached and "no smooth path" in why:
                print(f"   ↳ glide 需微小倾角 ({why})，自动切换慢速 move_tool_to 下放...")
                reached, why = runner.move_tool_to(d.skill, target_xyz, yaw, grip)
        else:
            reached, why = runner.move_tool_to(d.skill, target_xyz, yaw, grip)
        if d.skill in ("close_gripper", "open_gripper"):
            runner.hold(0.8, grip)
        task.after(d.skill, reached, state, pose)
        event["outcome"] = "reached" if reached else "stopped"
        event["reason"] = why
        event["holding"] = arm.holding()
        event["gripper_mm"] = round(arm.gripper_width_m() * 1000.0, 1)
        if d.skill == "open_gripper" and task.need_clear_replan:
            print(f"   ↳ ⚠️ 检测到抓空（第 {task.recoveries} 次），即将退回清视野重新定位目标！")
            if rec:
                rec.note(f"recovery #{task.recoveries}")
        else:
            print(f"   ↳ {event['outcome']} {why} | holding={event['holding']} grip={event['gripper_mm']}mm")
        if rec and why:
            rec.note(f"stopped: {why[:60]}")

        if reached:
            consecutive_stops = 0
        else:
            consecutive_stops += 1
            if consecutive_stops >= 3:
                print("⛔ 连续 3 次运动被安全层中止，自动退出。")
                return "stopped_repeatedly", task.recoveries

    return "step_limit", task.recoveries


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal LLM pick-and-place on real Piper-X.")
    parser.add_argument("prompt_pos", nargs="?", default="", help="Task prompt (positional)")
    parser.add_argument("-p", "--prompt", dest="prompt_opt", default="", help="Task prompt")
    parser.add_argument(
        "--mode",
        choices=("hybrid", "step", "local"),
        default="hybrid",
        help="hybrid (default): VLM plan + local fast execution + VLM verify; step: VLM every step; local: no API",
    )
    parser.add_argument("--tag", default="", help="Optional experiment tag for the summary table")
    parser.add_argument("--target", default="", help="Manual pick target (e.g. yellow / soda can)")
    parser.add_argument("--place", default="tray", help="Manual place target when --target is set (default: tray)")
    parser.add_argument("--can", default="", help="Follower CAN port (default: auto-detect)")
    parser.add_argument("--camera", default=FIXED_CAMERA_SERIAL, help="Fixed RealSense serial")
    parser.add_argument("--calib", type=Path, default=CALIB, help="Calibration JSON path")
    parser.add_argument("--tcp-mm", type=float, default=None, help="Override TCP distance (mm)")
    parser.add_argument("--yaw-deg", type=float, default=90.0, help="Grasp yaw in deg (90 = fingers open along Y)")
    parser.add_argument("--speed", type=int, default=10, help="Firmware speed percent (default: 10)")
    parser.add_argument("--no-home", action="store_true", help="Skip moving to PIPERX_HOME_JOINTS before starting")
    parser.add_argument("--home", action="store_true", help="Move smoothly to PIPERX_HOME_JOINTS before starting (default)")
    parser.add_argument("--exit-teach", action="store_true", help="Exit TEACHING_MODE via reset_arm (ONLY when arm is resting!)")
    parser.add_argument("--model", default="gpt-6.2-sol", help="API model name (default: gpt-6.2-sol; pass 'env' to use .env)")
    parser.add_argument("--local", action="store_true", help="Alias for --mode local")
    parser.add_argument("--no-verify", action="store_true", help="Skip final VLM visual verification in hybrid mode")
    parser.add_argument("--stack", action="store_true", help="Force box-stacking mode (auto-enabled when place_target is a carton)")
    parser.add_argument("--cup-height-mm", type=float, default=84.0, help="Measured cup height in mm for cup insertion (default: 84)")
    parser.add_argument("--dry-run", action="store_true", help="Do NOT enable or move the arm; only log decisions")
    parser.add_argument("--max-steps", type=int, default=25, help="Max steps per subtask")
    parser.add_argument("--no-record", action="store_true", help="Disable background video recording")
    args = parser.parse_args()

    mode = "local" if args.local else args.mode
    prompt = (args.prompt_opt or args.prompt_pos or "把黄色饮料盒竖直放入绿色托盘。").strip()
    do_home = not args.no_home

    if not args.calib.is_file():
        raise SystemExit(f"找不到标定文件 {args.calib}，请先运行: .venv/bin/python -I calibrate.py")

    calib_data = load_calibration(args.calib)
    tcp_m = (
        args.tcp_mm / 1000.0
        if args.tcp_mm is not None
        else float(calib_data.get("tcp_mm", PIPERX_TCP_M * 1000.0)) / 1000.0
    )

    kin = Kinematics("piper_x", tcp_m=tcp_m)
    astra = None if mode == "local" else Astra.from_env()
    if astra is not None and args.model and args.model.lower() != "env":
        astra.model = args.model
    detector = CartonDetector(Detector(backend="dino"))
    arm = Arm(ArmConfig(can_port=args.can, speed_percent=args.speed), enable=False, calib_path=args.calib)
    if not args.dry_run:
        arm.enable(exit_teach=args.exit_teach)
    cam = RealSense(640, 480, 30, serial=args.camera)
    rec = None

    t_run_start = time.monotonic()
    run_dir = Path("out/recordings") / (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_dry" if args.dry_run else "_piperx"))
    summary: dict = {
        "mode": "dry_run" if args.dry_run else "live",
        "exec_mode": mode,
        "tag": args.tag,
        "prompt": prompt,
        "model": "local_rule" if mode == "local" else astra.model,
        "can_port": arm.can_port,
        "tcp_m": tcp_m,
        "grasp_yaw_deg": float(args.yaw_deg),
        "speed_percent": args.speed,
        "subtasks": [],
        "recoveries": 0,
        "events": [],
        "status": "running",
    }

    try:
        frame = Frame(cam, args.calib)
        if not args.no_record:
            rec = Recorder(cam, arm, "dry" if args.dry_run else "piperx")
            run_dir = rec.dir
        else:
            run_dir.mkdir(parents=True, exist_ok=True)

        print(f"模式: {summary['mode']} ({mode}) | CAN: {arm.can_port} | 模型: {summary['model']} | 目录: {run_dir}")
        print(f"指令: {prompt}")

        if do_home and not args.dry_run:
            print("正在平滑移动至预备姿态 (PIPERX_HOME_JOINTS)...")
            if rec:
                rec.note("home")
            arm.home(seconds=4.0)
            arm.settle()
            err_deg = float(np.degrees(np.abs(arm.joints() - np.asarray(arm.cfg.home_joints)).max()))
            if err_deg > 12.0:
                raise RuntimeError(
                    f"归位未生效（当前关节与预备姿态相差 {err_deg:.1f}°）。请检查急停或示教模式！"
                )

        rgb, _ = cam.frames()
        subtasks: list[dict[str, str]] = []
        if args.target.strip():
            subtasks = [{"pick_target": args.target.strip().lower(), "place_target": args.place.strip().lower()}]
        elif mode == "local":
            raise SystemExit("--mode local 需要指定 --target (如 --target yellow)")
        elif mode == "hybrid":
            assert astra is not None
            print(f"正在请 {astra.model} 解析任务（支持单步/多步）...")
            t_plan = time.monotonic()
            subtasks, plan_note = astra.plan_tasks(prompt, list(CARTON_COLOURS), rgb)
            summary["plan"] = {"tasks": subtasks, "note": plan_note, "seconds": round(time.monotonic() - t_plan, 2)}
            print(f"规划完成 ({summary['plan']['seconds']}s): {subtasks} | {plan_note}")
            if rec:
                rec.note(f"plan {len(subtasks)} task(s)")
            if not subtasks:
                summary["status"] = "no_matching_target"
                return
        else:
            assert astra is not None
            print(f"正在请 {astra.model} 根据画面确定抓取目标...")
            target_label, note = astra.select_target(prompt, list(CARTON_COLOURS), rgb)
            summary["selection"] = {"target": target_label, "note": note}
            print(f"模型选定目标: {target_label} ({note})")
            if rec:
                rec.note(f"select {target_label}")
            if target_label == "none":
                summary["status"] = "no_matching_target"
                return
            subtasks = [{"pick_target": target_label, "place_target": args.place.strip().lower()}]

        summary["subtasks"] = subtasks
        summary["target"] = ",".join(t["pick_target"] for t in subtasks)

        gov = Governor(SafetyLimits())
        tray_slot_idx = 0
        final_status = "done"

        any_high_tower = False
        for idx, sub in enumerate(subtasks):
            pick_t, place_t = sub["pick_target"], sub["place_target"]
            is_stacking = args.stack or (place_t in CARTON_COLOURS)
            is_cup = (not is_stacking) and _is_cup(place_t)
            any_high_tower = any_high_tower or is_stacking or is_cup
            offset_xy = (0.0, 0.0)
            if place_t == "tray" and sum(1 for t in subtasks if t["place_target"] == "tray") > 1:
                offset_xy = MULTI_TRAY_SLOTS[tray_slot_idx % len(MULTI_TRAY_SLOTS)]
                tray_slot_idx += 1

            print(f"\n--- 子任务 {idx + 1}/{len(subtasks)}: 抓取 '{pick_t}' -> 放入 '{place_t}' (stack={is_stacking}, cup={is_cup}, 槽位偏移 {offset_xy}) ---")
            if idx > 0 and not args.dry_run:
                arm.home(seconds=3.0)
                arm.settle()

            st, recov = _execute_subtask(
                subtask_idx=idx,
                pick_target=pick_t,
                place_target=place_t,
                place_offset_xy=offset_xy,
                stacking=is_stacking,
                cup_insert=is_cup,
                cup_height_m=args.cup_height_mm / 1000.0,
                run_dir=run_dir,
                prompt=prompt,
                mode=mode,
                yaw_rad=math.radians(args.yaw_deg),
                max_steps=args.max_steps,
                dry_run=args.dry_run,
                cam=cam,
                arm=arm,
                kin=kin,
                detector=detector,
                frame=frame,
                gov=gov,
                astra=astra,
                rec=rec,
                summary=summary,
            )
            summary["recoveries"] += recov
            if st != "done":
                final_status = st
                break

        # Final closed-loop visual verification in hybrid mode.
        if mode == "hybrid" and final_status == "done" and not args.dry_run and not args.no_verify and astra is not None:
            if any_high_tower:
                # Stay high above the stacked/inserted object rather than sweeping down to home!
                pose_now = kin.tool_pose(arm.joints())
                clear_runner = Runner(arm=arm, kin=kin, gov=gov)
                clear_runner.move_tool_to("clear_view", np.array([0.24, 0.16, max(0.255, float(pose_now[2]))]), math.pi / 2, 1.0)
                arm.settle()
            else:
                arm.home(seconds=2.5)
                arm.settle()
            rgb_final, _ = cam.frames()
            exec_desc = f"Completed {len(subtasks)} subtask(s) {subtasks} with {summary['recoveries']} recovery cycle(s)."
            print(f"正在请 {astra.model} 进行终局视觉验收...")
            t_ver = time.monotonic()
            verified, vnote = astra.verify_done(prompt, exec_desc, rgb_final)
            summary["verification"] = {
                "done": verified,
                "note": vnote,
                "seconds": round(time.monotonic() - t_ver, 2),
            }
            print(f"视觉验收 ({summary['verification']['seconds']}s): done={verified} | {vnote}")
            if rec:
                rec.note(f"verify {'OK' if verified else 'FAIL'}")
            if not verified:
                final_status = "verify_failed"

        summary["status"] = final_status
        summary["safety_events"] = gov.summary()
        summary["api_calls"] = astra.calls if astra else 0
        summary["total_tokens"] = astra.total_tokens if astra else 0
    except KeyboardInterrupt:
        print("\n⚠️  收到 Ctrl+C，保持当前姿态并安全退出（未断电）。")
        summary["status"] = "interrupted"
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if rec is not None:
            rec.close()
        cam.close()
        arm.close(disable=False)
        run_dir.mkdir(parents=True, exist_ok=True)
        summary["total_s"] = round(time.monotonic() - t_run_start, 1)
        (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        if summary["mode"] == "live":
            try:
                from summarize_runs import summarize_all
                summarize_all()
            except Exception as exc:
                print(f"(自动汇总跳过: {exc})")
        calls = astra.calls if astra else 0
        toks = astra.total_tokens if astra else 0
        print(
            f"结束状态: {summary['status']} | 模式: {mode} | 用时: {summary['total_s']}s | "
            f"恢复: {summary['recoveries']} 次 | API调用: {calls} 次 | Tokens: {toks} | 目录: {run_dir}"
        )


if __name__ == "__main__":
    main()
