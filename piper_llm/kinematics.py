"""Forward and inverse kinematics for Piper-X (URDF) and upstream PiPER (MJCF)."""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import numpy.typing as npt

from piper_llm.config import (
    JOINT_HIGH,
    JOINT_LOW,
    PIPERX_JOINT_HIGH,
    PIPERX_JOINT_LOW,
    PIPERX_TCP_M,
    PIPERX_TIP_OFFSET_M,
    ROOT,
)

Vec = npt.NDArray[np.float64]
GRASP_OFFSET_M = 0.12  # upstream PiPER link6 -> finger pads
TIP_OFFSET_M = 0.015  # finger pads -> closed fingertips
R_DOWN = np.diag([-1.0, 1.0, -1.0])  # tool pointing straight down
MJCF = Path(__file__).resolve().parent / "assets" / "agilex_piper" / "piper.xml"
PIPERX_URDF = (
    ROOT.parent
    / "Teleop_Data_Collection"
    / "third_party"
    / "agilex-arm-gravity-compensation"
    / "piper_x_description"
    / "urdf"
    / "piper_x_description.urdf"
)


def find_mjcf(explicit: str | None = None) -> Path:
    for candidate in (explicit, os.environ.get("PIPER_MJCF"), MJCF):
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().resolve()
    raise FileNotFoundError(f"PiPER MJCF not found at {MJCF}. Set PIPER_MJCF.")


def find_piperx_urdf(explicit: str | None = None) -> Path:
    for candidate in (explicit, os.environ.get("PIPERX_URDF"), PIPERX_URDF):
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().resolve()
    raise FileNotFoundError(
        f"Piper-X URDF not found at {PIPERX_URDF}. Set PIPERX_URDF to piper_x_description.urdf."
    )


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def tool_rotation(target_xyz: Vec, yaw: float, tilt: float = 0.0, about_fingers: bool = False) -> np.ndarray:
    """Tool pointing down with the given yaw, optionally leaned outward by `tilt` (rad)."""
    if about_fingers:
        return _rz(yaw) @ _ry(-tilt) @ R_DOWN
    phi = math.atan2(float(target_xyz[1]), float(target_xyz[0]))
    return _rz(phi) @ _ry(-tilt) @ _rz(-phi) @ _rz(yaw) @ R_DOWN


class Kinematics:
    """Tool-point forward and inverse kinematics using MuJoCo."""

    def __init__(
        self,
        arm_type: str = "piper_x",
        tcp_m: float | None = None,
        tip_offset_m: float = PIPERX_TIP_OFFSET_M,
        model_path: str | None = None,
    ) -> None:
        import mujoco

        self._mj = mujoco
        self.arm_type = arm_type.lower()
        self.tip_offset_m = float(tip_offset_m)

        if self.arm_type == "piper_x":
            self.tcp_m = float(PIPERX_TCP_M if tcp_m is None else tcp_m)
            urdf_path = find_piperx_urdf(model_path)
            root = ET.fromstring(urdf_path.read_bytes())
            # Strip visual/collision DAE references: MuJoCo only needs the kinematic tree.
            for link in root.findall("link"):
                for node in list(link.findall("visual")) + list(link.findall("collision")):
                    link.remove(node)
            spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
            self.joint_low = np.asarray(PIPERX_JOINT_LOW, dtype=np.float64)
            self.joint_high = np.asarray(PIPERX_JOINT_HIGH, dtype=np.float64)
            self.wrist_pitch_idx = 3  # J4 is wrist pitch on Piper-X
        elif self.arm_type == "piper":
            self.tcp_m = float(GRASP_OFFSET_M if tcp_m is None else tcp_m)
            spec = mujoco.MjSpec.from_file(str(find_mjcf(model_path)))
            for key in list(spec.keys):
                spec.delete(key)
            self.joint_low = np.asarray(JOINT_LOW, dtype=np.float64)
            self.joint_high = np.asarray(JOINT_HIGH, dtype=np.float64)
            self.wrist_pitch_idx = 4  # J5 is wrist pitch on PiPER
        else:
            raise ValueError(f"Unsupported arm_type: {arm_type!r} (expected 'piper_x' or 'piper')")

        spec.body("link6").add_site(name="tool", pos=[0.0, 0.0, self.tcp_m], size=[0.005, 0, 0], group=4)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site("tool").id
        self.qadr = np.array([self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 7)])
        self.dofadr = np.array([self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 7)])

    def tool_pose(self, q: Vec) -> Vec:
        """[x, y, z, yaw] of the tool point in the base frame."""
        self.data.qpos[self.qadr] = np.asarray(q, dtype=np.float64)
        self._mj.mj_kinematics(self.model, self.data)
        pos = self.data.site_xpos[self.site].copy()
        rot = self.data.site_xmat[self.site].reshape(3, 3)
        a = rot @ R_DOWN
        return np.array([pos[0], pos[1], pos[2], math.atan2(a[1, 0], a[0, 0])])

    def tool_point(self, q: Vec, along: float = 0.0) -> Vec:
        """Base-frame position of a point on the tool axis, `along` m past the tool point."""
        self.data.qpos[self.qadr] = np.asarray(q, dtype=np.float64)
        self._mj.mj_kinematics(self.model, self.data)
        rot = self.data.site_xmat[self.site].reshape(3, 3)
        return np.asarray(self.data.site_xpos[self.site] + rot @ np.array([0.0, 0.0, along]))

    def ik(
        self,
        target_xyz: Vec,
        yaw: float,
        seed: Vec,
        iters: int = 80,
        tilt: float = 0.0,
        about_fingers: bool = False,
    ) -> tuple[Vec, float]:
        """Damped least-squares IK for a tool target. Returns (q, position error in m)."""
        mj = self._mj
        target = np.asarray(target_xyz, dtype=np.float64)
        rot = tool_rotation(target, yaw, tilt, about_fingers)
        q = np.asarray(seed, dtype=np.float64).copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        eye = np.eye(6)
        err = float("inf")
        for _ in range(iters):
            self.data.qpos[self.qadr] = q
            mj.mj_kinematics(self.model, self.data)
            mj.mj_comPos(self.model, self.data)
            pos = self.data.site_xpos[self.site]
            cur = self.data.site_xmat[self.site].reshape(3, 3)
            e_pos = target - pos
            err = float(np.linalg.norm(e_pos))
            r = rot @ cur.T
            angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
            axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
            e_rot = axis / (2 * math.sin(angle)) * angle if angle > 1e-6 else 0.5 * axis
            if err < 5e-4 and angle < 5e-3:
                break
            mj.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            jp, jr = jacp[:, self.dofadr], jacr[:, self.dofadr]
            pinv = jp.T @ np.linalg.inv(jp @ jp.T + 1e-4 * np.eye(3))
            dq = pinv @ (e_pos * min(1.0, 0.05 / max(err, 1e-9)))
            null = eye - pinv @ jp
            jrn = jr @ null
            dq2 = jrn.T @ np.linalg.solve(
                jrn @ jrn.T + 5e-2 * np.eye(3),
                e_rot * min(1.0, 0.1 / max(angle, 1e-9)) - jr @ dq,
            )
            dq = dq + null @ dq2
            scale = float(np.max(np.abs(dq)))
            if scale > 0.15:
                dq *= 0.15 / scale
            q = q + dq
        return q, err
