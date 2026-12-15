"""Read-only lab tools for the fixed D455, SocketCAN and eye-to-base calibration."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .camera import Frame, RealSense, fit_transform
from .diagnostics import FIXED, WRIST, monitor, ports

HEADER = ["role", "u", "v", "base_x_mm", "base_y_mm", "base_z_mm"]


def capture(seconds=0, preview=False):
    out = Path(f"out/camera-{time.time_ns()}")
    out.mkdir(parents=True)
    cam = RealSense(640, 480, 30, serial=FIXED)
    video = None
    try:
        intr = cam.intrinsics
        meta = dict(serial=cam.serial, width=intr.width, height=intr.height,
                    fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, scale=cam.scale,
                    distortion=intr.model.name, coeffs=list(intr.coeffs), aligned_to="color")
        if seconds:
            video = cv2.VideoWriter(str(out/"fixed.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640,480))
            if not video.isOpened():
                raise RuntimeError("Cannot open video encoder")
        start = time.monotonic()
        times = []
        while True:
            rgb, depth = cam.frames()
            if rgb.shape != (480,640,3) or depth.shape != (480,640) or not np.any(depth > 0):
                raise ValueError("Invalid aligned RGB-D")
            times.append(time.monotonic()-start)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if video is not None:
                video.write(bgr)
            if preview:
                cv2.imshow("D455 - space to save / Esc to cancel", bgr)
                key = cv2.waitKey(1)
                if key == 27:
                    raise RuntimeError("Capture cancelled")
                if key == 32:
                    break
            if not preview and times[-1] >= seconds:
                break
        Image.fromarray(rgb).save(out/"rgb.png")
        np.save(out/"depth_m.npy", depth)
        (out/"camera.json").write_text(json.dumps(meta, indent=2))
        (out/"seconds.json").write_text(json.dumps(times))
        print(out, len(times), "frames, valid depth fraction", float(np.mean(depth > 0)))
    finally:
        if video is not None:
            video.release()
        cam.close()
        if preview:
            cv2.destroyAllWindows()


def snapshot(folder):
    meta = json.loads((folder/"camera.json").read_text())
    depth = np.load(folder/"depth_m.npy", allow_pickle=False)
    rgb = np.array(Image.open(folder/"rgb.png").convert("RGB"))
    if (meta["serial"] != FIXED or meta["aligned_to"] != "color" or
            depth.shape != (meta["height"], meta["width"]) or depth.shape != (480,640)
            or rgb.shape[:2] != depth.shape or not min(meta["fx"], meta["fy"]) > 0):
        raise ValueError("Wrong camera or RGB-D profile")
    return meta, rgb, depth


def deproject(meta, depth, u, v):
    import pyrealsense2 as rs

    x, y = int(round(u)), int(round(v))
    if not (2 <= x < depth.shape[1]-2 and 2 <= y < depth.shape[0]-2):
        raise ValueError("Marker outside depth image")
    patch = depth[y-2:y+3,x-2:x+3]
    valid = patch[(patch > .05) & (patch < 3)]
    if len(valid) < 13 or np.percentile(valid,90) - np.percentile(valid,10) > .015:
        raise ValueError(f"Missing or mixed depth near ({x}, {y})")
    intr = rs.intrinsics()
    for k in ("width","height","fx","fy","coeffs"):
        setattr(intr,k,meta[k])
    intr.ppx, intr.ppy = meta["cx"], meta["cy"]
    intr.model = rs.distortion.__members__[meta["distortion"]]
    if intr.model == rs.distortion.modified_brown_conrady:
        raise ValueError("Unsupported deprojection model")
    point = np.array(rs.rs2_deproject_pixel_to_point(intr,[float(u),float(v)],float(np.median(valid))))
    if not np.isfinite(point).all():
        raise ValueError("Nonfinite camera point")
    return point


def mark(folder):
    meta, rgb, depth = snapshot(folder)
    clicks = []
    title = "6+ fit, last 2 check | u undo, Enter save, Esc exit"
    cv2.namedWindow(title)

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            try:
                deproject(meta, depth, x, y)
                clicks.append((x,y))
            except ValueError as exc:
                print(exc)

    cv2.setMouseCallback(title, click)
    try:
        while True:
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for i, (x,y) in enumerate(clicks,1):
                cv2.drawMarker(img,(x,y),(0,0,255),markerSize=8)
                cv2.putText(img,str(i),(x+3,y-4),0,.5,(0,0,255),2)
            cv2.imshow(title,img)
            key = cv2.waitKey(30)
            if key == 27:
                return
            if key == ord("u") and clicks:
                clicks.pop()
            if key in (10,13) and len(clicks) >= 8:
                break
        with (folder/"points.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADER)
            for i, (x,y) in enumerate(clicks):
                writer.writerow(["check" if i >= len(clicks)-2 else "fit",x,y,"","",""])
        cv2.imwrite(str(folder/"markers.png"),img)
    finally:
        cv2.destroyAllWindows()


def calibrate(folder):
    meta, _, depth = snapshot(folder)
    groups = {"fit": [], "check": []}
    pixels, bases = [], []
    with (folder/"points.csv").open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("Wrong calibration columns or units")
        for role,u,v,x,y,z in reader:
            px = np.array([float(u),float(v)])
            base = np.array([float(x),float(y),float(z)]) / 1000
            if (not np.isfinite(base).all() or np.linalg.norm(base) > 1.2 or
                    any(np.linalg.norm(px-p) < 5 for p in pixels) or
                    any(np.linalg.norm(base-b) < .005 for b in bases)):
                raise ValueError("Invalid or duplicate marker")
            pixels.append(px)
            bases.append(base)
            groups[role].append((deproject(meta, depth, *px),base))
    if len(groups["fit"]) < 6 or len(groups["check"]) < 2:
        raise ValueError("Need 6 fit and 2 independent check points")
    source, target = map(np.array,zip(*groups["fit"]))
    for points in (source, target):
        if np.linalg.svd(points-points.mean(0),compute_uv=False)[1] < .04:
            raise ValueError("Markers too concentrated or collinear")
    rot, pos = fit_transform(source, target)
    Frame.from_transform(None,rot,pos)
    errors = {role:[round(float(np.linalg.norm(rot@p+pos-b))*1000,3) for p,b in pairs]
              for role,pairs in groups.items()}
    print("Residuals (mm)", errors)
    if max(errors["fit"]+errors["check"]) > 5:
        raise ValueError("Residual over 5 mm. Check coordinates, depth and installation.")
    record = dict(camera=meta, rotation=rot.tolist(), translation=pos.tolist(), errors_mm=errors,
                  method="fixed_D455_to_base", created_ns=time.time_ns())
    output = folder/f"calibration-{record['created_ns']}.json"
    with output.open("x") as f:
        json.dump(record,f,indent=2)
    print(output)
    return output


def locate(folder, calibration):
    from .perception import DINO_LOCAL, Detector, carton_colour
    from .rua import Observations

    meta, rgb, depth = snapshot(folder)
    cal = json.loads(calibration.read_text())
    if cal.get("method") != "fixed_D455_to_base" or cal.get("camera") != meta:
        raise ValueError("Calibration and current camera profile do not match")
    frame = Frame.from_transform(None,cal["rotation"],cal["translation"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    if not (DINO_LOCAL/"model.safetensors").is_file():
        raise ValueError("Missing local DINO weights")
    boxes = []
    for d in Detector().detect(rgb, ["milk carton","green tray"]):
        label = carton_colour(rgb,d.box) if d.phrase == "milk carton" else "tray"
        boxes.append(dict(label=label, xyxy=list(d.box), score=d.score))
    obs = Observations(boxes)
    points = {}
    for name,d in obs.hits.items():
        p = frame.rot @ deproject(meta,depth,*d.centre) + frame.pos
        points[name] = p.tolist()
    result = dict(surface_points_m=points, layout=obs.layout, detections=boxes,
                  calibration=str(calibration), purpose="inspection only")
    (folder/"locations.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def reach(folder, profile):
    """Preview measured waypoints only. Never accept the simulated TCP by default."""
    from .piperx import PiperX
    from .rua import COLOURS, Observations, require
    from .safety import Governor

    observed = json.loads((folder/"locations.json").read_text())
    obs = Observations(observed["detections"])
    cfg = json.loads(profile.read_text())
    if any(cfg.get(k) is None for k in ("tcp_m","pick_z_m","carry_z_m","release_z_m","yaw_rad","seed_rad")):
        raise ValueError("Fill the measured profile first")
    kin = PiperX(float(cfg["tcp_m"]))
    pick_z, carry_z, release_z, yaw = [float(cfg[k]) for k in
                                     ("pick_z_m","carry_z_m","release_z_m","yaw_rad")]
    if not (0 < pick_z < carry_z and 0 < release_z < carry_z):
        raise ValueError("Invalid measured heights")
    seed = np.asarray(cfg["seed_rad"], dtype=float)
    if seed.shape != (6,) or not np.all((seed>=kin.low) & (seed<=kin.high)):
        raise ValueError("Invalid reference IK seed")
    points = observed["surface_points_m"]
    gov = Governor()
    result = {}
    for colour in COLOURS:
        if obs.inside(colour):
            raise ValueError("Ambiguous target inside tray projection")
        q = seed
        result[colour] = []
        for label, key, z in (("above",colour,carry_z), ("grasp",colour,pick_z),
                              ("lift",colour,carry_z), ("tray","tray",carry_z),
                              ("release","tray",release_z), ("retreat","tray",carry_z)):
            point = np.array([*points[key][:2],z])
            require(gov.check_target(label, point))
            q, err = kin.checked_ik(point,yaw,q)
            result[colour].append(dict(waypoint=label, xyz_m=point.tolist(), error_mm=1000*err))
    output = folder/f"reach-{time.time_ns()}.json"
    output.write_text(json.dumps(result, indent=2))
    print("IK endpoints only, no motion or collision test", output)
    return result


def assess(folder, colour):
    """Explicit opt-in to send one fixed RGB photo, for a stationary scene only."""
    from .deciders import Astra
    from .rua import COLOURS, Observations

    _, rgb, _ = snapshot(folder)
    locations = json.loads((folder/"locations.json").read_text())
    obs = Observations(locations["detections"])
    if obs.inside(colour):
        raise ValueError("Target overlaps tray. Confirm depth and placement locally.")
    agent = Astra.from_env()
    decision = agent.choose({}, {"approach_target": "Approach the requested carton if visible",
                                 "stop": "Uncertain, absent or already in tray"},
                            f"将{COLOURS[colour]}色饮料盒放进绿色托盘。", {"initial scene":rgb})
    agrees = (decision.skill == "approach_target" and decision.raw["target"] == colour
              and decision.raw["layout"] == obs.layout)
    report = dict(decision=decision.raw, requested=colour, seconds=agent.seconds, model=agent.model,
                  usage=agent.usage, matches_local=agrees, mode="no motion")
    (folder/f"decision-{time.time_ns()}.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(report)
    if not agrees:
        raise ValueError("Decision differs from local observation or indicates stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("ports")
    subs.add_parser("feedback")
    api = subs.add_parser("assess")
    api.add_argument("folder", type=Path)
    api.add_argument("--colour", required=True, choices=["red","yellow","blue"])
    api.add_argument("--send-images", action="store_true", required=True)
    cap = subs.add_parser("capture")
    options = cap.add_mutually_exclusive_group()
    options.add_argument("--seconds", type=int, default=0)
    options.add_argument("--preview", action="store_true")
    for action in ("mark","calibrate","locate","reach"):
        p = subs.add_parser(action)
        p.add_argument("folder", type=Path)
        if action == "reach":
            p.add_argument("profile", type=Path)
        if action == "locate":
            p.add_argument("calibration", type=Path)
    args = parser.parse_args()
    if args.command == "ports":
        print("CAN",ports(),"expected cameras: fixed",FIXED,"wrist",WRIST)
    elif args.command == "feedback":
        print(json.dumps(monitor(),indent=2))
    elif args.command == "assess":
        assess(args.folder,args.colour)
    elif args.command == "capture":
        if args.seconds < 0:
            parser.error("Seconds must be nonnegative")
        capture(args.seconds,args.preview)
    elif args.command == "reach":
        reach(args.folder, args.profile)
    elif args.command == "mark":
        mark(args.folder)
    elif args.command == "calibrate":
        calibrate(args.folder)
    else:
        locate(args.folder,args.calibration)


if __name__ == "__main__":
    main()
