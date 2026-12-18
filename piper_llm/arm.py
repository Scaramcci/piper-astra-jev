"""Piper-X arm control through piper_control (AgileX piper_sdk wrapper).

Unlike upstream PiPER's Arm(), this driver NEVER calls reset_arm(),
reset_gripper(), or zero_joint3_at_fold(), and NEVER cuts motor torque on
close() unless explicitly requested.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from piper_llm.config import (
    CALIB,
    JOINT_HIGH,
    JOINT_LOW,
    PIPERX_JOINT_HIGH,
    PIPERX_JOINT_LOW,
    ArmConfig,
    joint_offsets,
)

Vec = npt.NDArray[np.float64]
JOINT_SIGN = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])


def _check_can_up(can_port: str) -> None:
    state_file = Path("/sys/class/net") / can_port / "operstate"
    if not state_file.is_file():
        raise RuntimeError(
            f"CAN interface {can_port!r} not found. Check USB-CAN cable or pass --can <iface>."
        )
    if state_file.read_text().strip().lower() != "up":
        raise RuntimeError(
            f"CAN interface {can_port!r} is DOWN. Bring it up first:\n"
            f"  sudo ip link set {can_port} up type can bitrate 1000000"
        )


class Arm:
    """Joint-space control of a Piper-X (or PiPER) arm over SocketCAN."""

    def __init__(
        self,
        cfg: ArmConfig = ArmConfig(),
        *,
        enable: bool = True,
        calib_path: Path = CALIB,
    ) -> None:
        from piper_control import piper_init, piper_interface

        self.cfg = cfg
        self.can_port = cfg.resolved_can_port()
        _check_can_up(self.can_port)

        self._init = piper_init
        self._stop_code = piper_interface.EmergencyStop.STOP
        arm_enum = (
            piper_interface.PiperArmType.PIPER_X
            if cfg.arm_type.lower() == "piper_x"
            else piper_interface.PiperArmType.PIPER
        )
        grip_enum = (
            piper_interface.PiperGripperType.V2
            if cfg.gripper_type.lower() == "v2"
            else piper_interface.PiperGripperType.V1
        )
        self.robot = piper_interface.PiperInterface(
            can_port=self.can_port,
            piper_arm_type=arm_enum,
            piper_gripper_type=grip_enum,
        )
        time.sleep(0.3)

        self.gripper_max_m = float(self.robot.gripper_angle_max)
        if cfg.arm_type.lower() == "piper_x":
            self.joint_low = np.asarray(PIPERX_JOINT_LOW, dtype=np.float64)
            self.joint_high = np.asarray(PIPERX_JOINT_HIGH, dtype=np.float64)
        else:
            self.joint_low = np.asarray(JOINT_LOW, dtype=np.float64)
            self.joint_high = np.asarray(JOINT_HIGH, dtype=np.float64)

        self.offsets = np.asarray(joint_offsets(calib_path), dtype=np.float64)
        self._last_gripper_cmd: float | None = None
        if enable:
            self.enable()

    def enable(self, *, exit_teach: bool = False) -> None:
        """Enable arm and gripper without resetting/dropping torque, and verify CAN_COMMAND mode."""
        from piper_control import piper_interface

        if exit_teach and self.robot.control_mode != piper_interface.ControlMode.CAN_COMMAND:
            # Only when explicitly requested (arm resting/supported): cycle enable to exit TEACHING_MODE.
            self._init.reset_arm(self.robot)
        elif not self.robot.is_arm_enabled():
            self._init.enable_arm(self.robot)

        # Always enforce CAN joint mode and the configured speed limit (e.g., 10%).
        self.robot.set_arm_mode(speed=self.cfg.speed_percent)
        if not self.robot.is_gripper_enabled():
            self._init.enable_gripper(self.robot)
        time.sleep(0.2)

        mode = self.robot.control_mode
        if mode != piper_interface.ControlMode.CAN_COMMAND:
            raise RuntimeError(
                f"机械臂当前处于 {mode.name} 模式，无法响应 CAN 控制！\n"
                "请先按一下机械臂身上的示教按钮退出示教模式（指示灯不再闪烁）；\n"
                "或者确认机械臂已稳妥折叠/有人托住后，加 `--exit-teach` 重新运行。"
            )

    # --- state ---------------------------------------------------------------
    def is_enabled(self) -> bool:
        return bool(self.robot.is_arm_enabled())

    def joints(self) -> Vec:
        """Six joint angles in radians, in the model's convention."""
        return np.asarray(self.robot.get_joint_positions(), dtype=np.float64) * JOINT_SIGN + self.offsets

    def gripper_width_m(self) -> float:
        """Raw measured gripper opening in metres."""
        return float(self.robot.get_gripper_state()[0])

    def gripper(self) -> float:
        """Normalized opening, 0 closed .. 1 open."""
        return float(np.clip(self.gripper_width_m() / self.gripper_max_m, 0.0, 1.0))

    def holding(self) -> bool:
        """True when fingers were commanded closed but stopped on an object (proprioception)."""
        cmd = self._last_gripper_cmd
        return cmd is not None and cmd < 0.2 and 0.12 < self.gripper() < 0.88

    def closed(self) -> bool:
        """True when the fingers were last commanded closed."""
        cmd = self._last_gripper_cmd
        return cmd is not None and cmd < 0.2

    def jammed(self) -> bool:
        """Fingers commanded shut but stopped nearly wide open."""
        cmd = self._last_gripper_cmd
        return cmd is not None and cmd < 0.2 and self.gripper() >= 0.88

    # --- commands ------------------------------------------------------------
    def command_joints(self, q: Vec, gripper: float, clamp: bool = True) -> None:
        """Send one joint + gripper command, clamped to safe joint limits."""
        q = np.asarray(q, dtype=np.float64)
        if clamp:
            q = np.clip(q, self.joint_low, self.joint_high)
        self.robot.command_joint_positions(((q - self.offsets) * JOINT_SIGN).tolist())
        grip = float(np.clip(gripper, 0.0, 1.0))
        self.robot.command_gripper(
            position=grip * self.gripper_max_m,
            effort=self.cfg.gripper_effort_nm,
        )
        self._last_gripper_cmd = grip

    def move_to(self, q: Vec, gripper: float, seconds: float = 4.0, clamp: bool = True) -> None:
        """Smoothly interpolated joint move (e.g., homing)."""
        start = self.joints()
        q = np.asarray(q, dtype=np.float64)
        steps = max(1, int(seconds * self.cfg.control_hz))
        for i in range(1, steps + 1):
            self.command_joints(start + (q - start) * i / steps, gripper, clamp)
            time.sleep(1.0 / self.cfg.control_hz)

    def home(self, seconds: float = 4.0) -> None:
        self.move_to(np.asarray(self.cfg.home_joints), 1.0, seconds=seconds)

    def park(self, seconds: float = 4.0) -> None:
        self.move_to(np.asarray(self.cfg.park_joints), 1.0, seconds=seconds)

    def settle(self, timeout: float = 3.0) -> None:
        """Wait until joints stop moving."""
        end = time.time() + timeout
        last = self.joints()
        while time.time() < end:
            time.sleep(0.25)
            now = self.joints()
            if np.degrees(np.abs(now - last).max()) < 0.2:
                return
            last = now

    # --- stopping ------------------------------------------------------------
    def stop(self) -> None:
        """Hold the current pose."""
        self.command_joints(self.joints(), self.gripper())

    def emergency_stop(self) -> None:
        """Firmware quick stop (EmergencyStop.STOP)."""
        self.robot.set_emergency_stop(self._stop_code)

    def disable(self) -> None:
        """Cut motor power where the arm is. ONLY call when the arm is supported!"""
        self._init.disable_arm(self.robot)
        self._init.disable_gripper(self.robot)

    def close(self, disable: bool = False) -> None:
        """Hold pose (if enabled) and disconnect CAN port. Does not drop torque by default."""
        try:
            if disable:
                self.disable()
            elif self.is_enabled():
                self.stop()
        finally:
            try:
                self.robot.piper.DisconnectPort()
            except Exception:
                pass

    def status_error(self) -> str | None:
        """Arm fault text, if the firmware reports one."""
        status = getattr(self.robot.get_arm_status(), "arm_status", None)
        err = getattr(status, "err_code", 0)
        return f"arm error code {err}" if err else None

    def __enter__(self) -> "Arm":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close(disable=False)
