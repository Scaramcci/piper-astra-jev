"""Limits and hardware defaults for Piper-X (and upstream PiPER)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALIB = ROOT / "calibration.local.json"

# Known bench hardware serials (can always be overridden by CLI/arguments).
FIXED_CAMERA_SERIAL = "254922306285"
WRIST_CAMERA_SERIAL = "260722303168"
FOLLOWER_CAN_SERIAL = "004E00244148570A20343133"
LEADER_CAN_SERIAL = "004000244148571320343133"

# Piper-X joint limits (rad): intersection of URDF and piper_control PIPER_X limits, inset by 0.03 rad.
PIPERX_JOINT_LOW = (-2.588, 0.03, -2.937, -1.54, -1.54, -2.849)
PIPERX_JOINT_HIGH = (2.588, 3.11, -0.03, 1.54, 1.54, 2.849)
PIPERX_GRIPPER_MAX_M = 0.10  # V2 100 mm gripper
# Vertical tool at ~(0.28, 0.0, 0.16) m, fingers opening along base Y (yaw = +90 deg).
PIPERX_HOME_JOINTS = (0.0, 1.46, -1.29, 1.49, 0.0, 0.0)
PIPERX_TCP_M = 0.125  # link6 origin to finger pad centre (CAD fingertips at 0.140 m)
PIPERX_TIP_OFFSET_M = 0.015  # pad centre to closed fingertips

# Upstream PiPER limits kept for backwards compatibility with original notebooks.
JOINT_LOW = (-2.5679, 0.05, -2.647, -1.695, -1.17, -1.695)
JOINT_HIGH = (2.5679, 3.09, -0.05, 1.695, 1.17, 1.695)
GRIPPER_MAX_M = 0.07


def find_can_port(serial: str = FOLLOWER_CAN_SERIAL, fallback: str = "can1") -> str:
    """Resolve SocketCAN interface name by USB adapter serial; fall back if not found."""
    net = Path("/sys/class/net")
    if net.is_dir():
        for iface in sorted(net.iterdir()):
            type_file = iface / "type"
            serial_file = iface / "device" / ".." / "serial"
            if type_file.is_file() and type_file.read_text().strip() == "280" and serial_file.is_file():
                if serial_file.read_text().strip() == serial:
                    return iface.name
    return fallback


def load_calibration(path: Path = CALIB) -> dict:
    return json.loads(Path(path).read_text())


def joint_offsets(path: Path = CALIB) -> tuple[float, ...]:
    """Optional joint zero corrections (rad) from calibration file; zeros by default."""
    try:
        data = load_calibration(path)
    except FileNotFoundError:
        return (0.0,) * 6
    return tuple(float(v) for v in data.get("joint_offsets", (0.0,) * 6))


@dataclass(frozen=True)
class ArmConfig:
    """Arm connection and motion settings. Start slow."""

    can_port: str = ""  # empty -> auto-detect follower CAN port by USB serial
    arm_type: str = "piper_x"  # "piper_x" or "piper"
    gripper_type: str = "v2"  # "v2" (100 mm) or "v1" (70 mm)
    control_hz: float = 15.0
    speed_percent: int = 10  # firmware speed limit; raise only after a clean run
    gripper_effort_nm: float = 1.0
    home_joints: tuple[float, ...] = PIPERX_HOME_JOINTS
    park_joints: tuple[float, ...] = (-1.6, 1.1, -0.9, 1.2, 0.0, 0.0)
    rest_wrist: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def resolved_can_port(self) -> str:
        return self.can_port or find_can_port()


@dataclass(frozen=True)
class SafetyLimits:
    """Hard software limits enforced below the decider."""

    table_z: float = 0.001  # no tool-pad centre below this (FK-verified table Z ≈ +0.001 m)
    workspace_low: tuple[float, float, float] = (0.10, -0.40, 0.005)
    workspace_high: tuple[float, float, float] = (0.62, 0.40, 0.42)
    max_step_m: float = 0.010  # per control step at cruise
    slow_step_m: float = 0.004  # per control step near the table/object
    caution_m: float = 0.06
    max_joint_step_rad: float = math.radians(12.0)  # catches IK branch flips (40+ deg) while allowing high-Z elbow moves
    first_action_max_m: float = 0.08
    max_deviation_m: float = 0.035
    min_confidence: float = 0.10


@dataclass(frozen=True)
class SceneConfig:
    """Object names, detection filters, and grasp/place heights (metres, base frame)."""

    target: str = "yellow"
    place_target: str = "tray"
    target_max_px: int = 380
    place_max_px: int = 500
    target_max_z: float = 0.25
    solid_rise: float = 0.010
    grasp_width_min: float = 0.015
    grasp_width_max: float = 0.075
    pad_depth: float = 0.025
    target_whole: tuple[str, ...] = ()
    # Bench measurements anchored to real FK calibration (table surface Z ≈ +0.001 m):
    # table = +0.001 m, tray floor = +0.006 m (+5 mm), tray rim = +0.023 m (+22 mm),
    # upright milk carton (64x38x102 mm) midpoint = +0.052 m on table, +0.057 m in tray.
    table_z: float = 0.001
    place_floor_z: float = 0.006
    place_rim_z: float = 0.023
    approach_z: float = 0.17
    grasp_z: float = 0.052
    place_z: float = 0.057
    grasp_yaw: float = math.pi / 2  # fingers open along base Y
    # When set, use this fixed grasp Z (tuned for 102 mm milk cartons); None = adapt from depth.
    fixed_grasp_z: float | None = 0.052
    # When set, tray XY uses camera ray intersected with this known base Z plane
    # (immune to D455 depth dropouts on the glossy green tray).
    fixed_tray_z: float | None = 0.006
    # Extra push (m) along horizontal camera ray when DINO box centre depth hits front face of object.
    grasp_depth_push_m: float = 0.018


HANDLE_SCENE = dict(target="handle", target_whole=("tool", "object"), target_max_px=600,
                    target_max_z=0.12, grasp_z=0.02, fixed_tray_z=None, grasp_depth_push_m=0.0)
TROWEL_SCENE = dict(target="tool", target_max_px=700, target_max_z=0.12, grasp_z=0.02,
                    fixed_tray_z=None, grasp_depth_push_m=0.0)
FITTING_SCENE = dict(target="metal object", target_max_px=250, target_max_z=0.06, grasp_z=0.02,
                     fixed_tray_z=None, grasp_depth_push_m=0.0)
