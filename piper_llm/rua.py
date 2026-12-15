"""Dry-run only. DINO detections -> PickPlace -> decision -> checked Piper-X IK."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .camera import Frame
from .config import SceneConfig
from .deciders import Astra, Decision, LAYOUTS
from .perception import Detection
from .piperx import PiperX, URDF_SHA
from .safety import Governor
from .skills import PICK_PLACE_SKILLS
from .task import PickPlace

COLOURS = {"red": "红", "yellow": "黄", "blue": "蓝"}
SKILLS = {k: v for k, v in PICK_PLACE_SKILLS.items() if k != "rotate_grasp"}
SKILLS["stop"] = "Abort on uncertainty or missing target/tray"
YAW = np.pi / 2  # simulated gripper closes along base y
SCENE = dict(approach_z=.145, grasp_z=.06, place_z=.075, target_max_z=.11, place_rim_z=.03)


class Observations:
    """A single fixed-camera detection frame, routed by unique colour."""
    def __init__(self, boxes):
        self.hits = {}
        for b in boxes:
            name = b["label"]
            if name not in (*COLOURS, "tray") or name in self.hits:
                raise ValueError("Ambiguous scene")
            x, y, u, v = b["xyxy"]
            if not (0 <= x < u <= 640 and 0 <= y < v <= 480 and .25 <= b["score"] <= 1):
                raise ValueError("Invalid detection")
            self.hits[name] = Detection(name, ((x+u)/2, (y+v)/2), (x, y, u, v), b["score"])
        if set(self.hits) != {*COLOURS, "tray"}:
            raise ValueError("Missing target, distractor or tray")
        ordered = sorted(COLOURS, key=lambda k: self.hits[k].centre[0])
        self.layout = "".join(k[0].upper() for k in ordered)

    def best(self, rgb, phrase, max_px):
        d = self.hits.get(phrase)
        if d and max(d.box[2]-d.box[0], d.box[3]-d.box[1]) <= max_px:
            return d
        return None

    def inside(self, colour):
        x, y = self.hits[colour].centre
        l, t, r, b = self.hits["tray"].box
        return l <= x <= r and t <= y <= b

    def simulated_depth(self):
        depth = np.full((480, 640), .8, np.float32)
        for name, d in self.hits.items():
            x, y, u, v = map(int, d.box)
            depth[y:v, x:u] = .715 if name != "tray" else .79
        camera = SimpleNamespace(fx=1000, fy=1000, cx=320, cy=240)
        frame = Frame.from_transform(camera, [[0,-1,0],[-1,0,0],[0,0,-1]], [.205,-.08,.8])
        return frame, depth


def expected_skill(s):
    if s["task_complete"]:
        return "done"
    if s["object_placed"]:
        return "retreat"
    if s["target_xy"] is None or s["place_target_xy"] is None or s["fingers_jammed"]:
        return "stop"
    if s["object_held"]:
        if s["over_place_target"]:
            return "open_gripper" if s["at_release_height"] else "lower_to_place"
        return "move_over_place" if s["at_carry_height"] else "lift"
    if s["gripper_closed"]:
        return "stop"
    if not s["over_target"]:
        return "approach_target"
    return "close_gripper" if s["at_grasp_height"] else "descend_to_target"


class MockAstra:
    calls = 0
    usage = {}
    model = "mock"

    def choose(self, state, skills, instructions, images):
        colour = next(k for k, cn in COLOURS.items() if cn + "色" in instructions)
        return Decision(expected_skill(state), note="rule-based simulation",
                        raw={"target": colour, "layout": state["initial_layout"]})


def require(check):
    ok, reason = check
    if not ok:
        raise ValueError(reason)


class SimArm:
    """No CAN, sleeping, contact physics or actuator commands."""
    def __init__(self, kin):
        self.kin, self.gov = kin, Governor()
        self.q, _ = kin.checked_ik([.255, -.16, .145], YAW, [0, 1.53, -1.31, 1.44, 0, 0])
        self.width = kin.stroke
        self.closing = False
        self.payload = None

    def holding(self):
        return self.payload is not None and self.closing and .01 < self.width < self.kin.stroke

    def closed(self):
        return self.closing

    def jammed(self):
        return self.closing and self.width >= self.kin.stroke

    def execute(self, skill, target, yaw, grip, task):
        start = self.kin.tool_pose(self.q)[:3]
        require(self.gov.check_target(skill, target))
        step = self.gov.step_size(skill, min(start[2], target[2]))
        count = max(1, int(np.ceil(np.linalg.norm(target-start) / step)))
        worst = 0.
        for point in np.linspace(start, target, count+1)[1:]:
            require(self.gov.check_target(skill, point))
            require(self.gov.check_first_action(skill, point, start))
            q, error = self.kin.checked_ik(point, yaw, self.q)
            require(self.gov.check_joint_step(skill, q, self.q))
            require(self.gov.check_deviation(skill, point, self.kin.tool_pose(q)[:3]))
            self.q = q
            worst = max(worst, error)
        if skill == "close_gripper":
            if np.linalg.norm(self.kin.tool_point(self.q)-task.grasp) < .003:
                self.payload = task.scene.target
        if skill == "open_gripper":
            if self.payload != task.scene.target or np.linalg.norm(self.kin.tool_point(self.q)[:2]-task.tray[:2]) > .003:
                raise ValueError("Simulated release not over tray")
            self.payload = None
        self.closing = grip == 0
        self.width = .042 if self.payload else grip * self.kin.stroke
        return dict(waypoints=count, worst_mm=1000*worst, q_rad=self.q.tolist(),
                    width_m=self.width, simulated_held=self.holding())


def resume_events(path, result):
    old = json.loads(path.read_text())
    for key in ("image", "image_sha256", "model", "mode", "target", "urdf", "boxes"):
        if old.get(key) != result[key]:
            raise ValueError("Replay mismatch: " + key)
    if old.get("success") or not old.get("stop"):
        raise ValueError("Expected a stopped simulation")
    return old["events"]


def episode(kin, boxes, rgb, colour, agent, events, prior=()):
    obs = Observations(boxes)
    if obs.inside(colour):
        raise ValueError("Target projects inside tray; confirm depth before acting")
    frame, depth = obs.simulated_depth()
    task = PickPlace(SceneConfig(target=colour, **SCENE), obs, frame)
    arm = SimArm(kin)
    instruction = f"将{COLOURS[colour]}色饮料盒放入绿色托盘。Use the current feedback after each simulated skill."
    for i in range(12):
        pose = kin.tool_pose(arm.q)
        state = task.observe(rgb, depth, pose, arm)
        task.grasp_yaw = YAW
        state["initial_layout"] = obs.layout
        state["opening_m"] = arm.width
        if task.problem or expected_skill(state) == "stop":
            raise ValueError(task.problem or "Invalid observation")
        view = dict(state)
        if agent.model != "mock":
            if i == 0:
                del view["initial_layout"]
            else:
                view["locked_target"] = colour
        event = dict(step=i, state=state)
        events.append(event)
        start = time.monotonic()
        if i < len(prior) and "feedback" in prior[i]:
            saved = prior[i]
            if saved["step"] != i or saved["state"] != state:
                raise ValueError("Replay state mismatch")
            d = Decision(saved["skill"], note=saved["note"], raw=saved["decision"])
            agent.history.append(d.skill)
            event.update(replayed=True, usage=saved["usage"], decision_s=saved["decision_s"])
        else:
            try:
                d = agent.choose(view, SKILLS, instruction, {"initial scene": rgb} if i == 0 else {})
            finally:
                event.update(replayed=False, usage=agent.usage, decision_s=time.monotonic()-start)
        if agent.calls:
            print("step", i, d.skill, flush=True)
        event.update(skill=d.skill, note=d.note, decision=d.raw)
        if d.raw["target"] != colour or d.raw["layout"] != obs.layout:
            raise ValueError("Target or layout mismatch")
        if d.skill != expected_skill(state):
            raise ValueError("Unexpected skill for observation: " + d.skill)
        require(arm.gov.check_precondition(d.skill, state))
        if d.skill == "done":
            return
        target, yaw, grip = task.target(d.skill, pose)
        if target is None:
            raise ValueError("No skill target")
        event["target_m"] = target.tolist()
        event["feedback"] = arm.execute(d.skill, target, yaw, grip, task)
        if event["replayed"]:
            previous = prior[i]
            if (previous["feedback"] != event["feedback"] or previous["target_m"] != event["target_m"]
                    or previous["decision"]["skill"] != d.skill):
                raise ValueError("Replay feedback mismatch")
        task.after(d.skill, True, state, pose)
    raise ValueError("Step limit reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("out/dino/report.json"))
    parser.add_argument("--frame", type=int, choices=range(1, 7))
    parser.add_argument("--colour", choices=COLOURS)
    parser.add_argument("--astra", action="store_true", help="paid Responses calls for one episode")
    parser.add_argument("--send-images", action="store_true")
    parser.add_argument("--resume", type=Path, help="resume a stopped Astra simulation")
    args = parser.parse_args()
    if args.resume and not args.astra:
        parser.error("--resume requires --astra")
    if args.astra != args.send_images or args.astra and not (args.frame and args.colour):
        parser.error("Paid mode requires --astra --send-images --frame N --colour NAME")
    report = json.loads(args.report.read_text())
    frames = {item["image"]: item for item in report["frames"]}
    kin = PiperX(.12)
    out = Path(f"out/{'astra' if args.astra else 'mock'}-{time.time_ns()}")
    out.mkdir(parents=True)
    print(out, flush=True)
    results = []
    for i in [args.frame] if args.frame else range(1, 7):
        name = f"frame-{i}.png"
        image = Path("out/vision") / name
        sha = hashlib.sha256(image.read_bytes()).hexdigest()
        rgb = np.array(Image.open(image).convert("RGB"))
        for colour in [args.colour] if args.colour else COLOURS:
            agent = Astra.from_env() if args.astra else MockAstra()
            events = []
            result = dict(frame=i, image=name, image_sha256=sha, target=colour, model=agent.model, mode="simulation",
                          detections=str(args.report), urdf=URDF_SHA, simulated="depth, extrinsics, TCP, arm, grip, placement",
                          success=False, events=events)
            try:
                boxes = frames[name]["detections"]
                obs = Observations(boxes)
                result.update(layout=obs.layout, boxes=boxes)
                if obs.layout != LAYOUTS[i-1]:
                    raise ValueError("Layout differs from dataset audit")
                if frames[name].get("sha256", sha) != sha:
                    raise ValueError("Detection report does not match image")
                prior = resume_events(args.resume, result) if args.resume else ()
                if prior:
                    result["resumed_from"] = str(args.resume)
                episode(kin, boxes, rgb, colour, agent, events, prior)
                result["success"] = True
            except (ValueError, RuntimeError, KeyError) as e:
                result["stop"] = str(e)
            result["api_calls"] = agent.calls
            print(i, colour, len(events), result.get("stop", "OK"), flush=True)
            (out/f"{i}-{colour}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            results.append({k:v for k,v in result.items() if k not in ("events","boxes")})
    (out/"summary.json").write_text(json.dumps(results, indent=2))
    if not all(r["success"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
