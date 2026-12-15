"""Piper-X URDF kinematics and bounds. No transport, device connection or actuator."""
from pathlib import Path
import hashlib
import xml.etree.ElementTree as ET

import mujoco
from piper_control import piper_interface as sdk
import numpy as np

from .kinematics import Kinematics, tool_rotation

URDF = (Path(__file__).resolve().parents[2] / "Teleop_Data_Collection/third_party"
        "/agilex-arm-gravity-compensation/piper_x_description/urdf/piper_x_description.urdf")
URDF_SHA = "bc580ef5a3ef7ca1c44b3c147eaf5aca74d3b5ebdcccb18edee14cf97cdc32f9"
# Follower snapshot 2026-12-13, not a deployment profile.
LIMITS = np.deg2rad([[-150, 150], [0, 180], [-170, 0], [-89, 89], [-89, 89], [-180, 180]])


class PiperX(Kinematics):
    def __init__(self, tcp_m, path=URDF):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != URDF_SHA:
            raise ValueError("Piper-X URDF changed. Review joint conventions first.")
        if not 0 < tcp_m < 0.3:
            raise ValueError("Invalid TCP length")
        root = ET.fromstring(raw)
        for link in root.findall("link"):
            for node in link.findall("visual") + link.findall("collision"):
                link.remove(node)  # no DAE conversion; kinematic checks only
        self._mj = mujoco
        self._compile(mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode")), tcp_m)
        bounds = np.array([self.model.joint(f"joint{i}").range for i in range(1, 7)])
        sdk_limits = sdk.get_joint_limits(sdk.PiperArmType.PIPER_X)
        self.low = np.maximum.reduce([bounds[:, 0], LIMITS[:, 0], sdk_limits["min"]]) + 0.03
        self.high = np.minimum.reduce([bounds[:, 1], LIMITS[:, 1], sdk_limits["max"]]) - 0.03
        self.stroke = float(self.model.joint("joint7").range[1] - self.model.joint("joint8").range[0])

        if not np.isclose(self.stroke, sdk.get_gripper_angle_max(sdk.PiperGripperType.V2)):
            raise ValueError("Incompatible gripper model")

    def checked_ik(self, xyz, yaw, seed):
        if not np.isfinite([*xyz, yaw, *seed]).all():
            raise ValueError("Nonfinite IK input")
        q, _ = self.ik(xyz, yaw, seed)
        pos = self.tool_pose(q)[:3]
        rot = self.data.site_xmat[self.site].reshape(3, 3)
        angle = np.arccos(np.clip((np.trace(rot.T @ tool_rotation(xyz, yaw)) - 1) / 2, -1, 1))
        err = float(np.linalg.norm(pos - xyz))
        if not (np.all((q >= self.low) & (q <= self.high)) and err < 0.001 and angle < 0.01):
            raise ValueError(f"Rejected IK, residual {err*1000:.2f} mm / {angle:.4f} rad, q={q.round(3)}")
        return q, err
