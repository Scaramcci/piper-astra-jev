"""Read-only SocketCAN checks. Resolve adapters by USB serial, never activate or transmit."""
import socket
import struct
import time
from pathlib import Path

import numpy as np

from .piperx import LIMITS

SERIALS = {"leader": "004000244148571320343133", "follower": "004E00244148570A20343133"}
FIXED = "254922306285"
WRIST = "260722303168"
FEEDBACK = (0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8)


def ports(root=Path("/sys/class/net")):
    result = {}
    for path in root.iterdir():
        if (path/"type").read_text().strip() != "280":
            continue
        serial = path / "device/../serial"
        if not serial.exists():
            continue
        value = serial.read_text().strip()
        for role, registered in SERIALS.items():
            if value == registered:
                if role in result:
                    raise ValueError("Duplicate CAN identity")
                result[role] = (path.name, (path/"operstate").read_text().strip())
    return result


def decode(frames):
    if any(len(frames.get(key, b"")) != 8 for key in FEEDBACK):
        raise ValueError("Incomplete CAN feedback")
    status = frames[0x2A1]
    if status[1] or any(status[6:]):
        raise ValueError(f"Controller status {status.hex()}")
    q = np.deg2rad(np.array([v for key in FEEDBACK[1:4]
                             for v in struct.unpack(">ii", frames[key])]) / 1000)
    opening = struct.unpack(">i", frames[0x2A8][:4])[0] / 1e6
    for i, (v, (lo, hi)) in enumerate(zip(q, LIMITS)):
        if not lo <= v <= hi:
            raise ValueError(f"J{i+1} {np.rad2deg(v):+.3f} deg outside historical limits")
    if not 0 <= opening <= .1:
        raise ValueError("Check gripper range")
    return dict(joints_rad=q.tolist(), opening_m=opening, status=status.hex())


def monitor():
    mapping = ports()
    if set(mapping) != set(SERIALS) or any(state != "up" for _, state in mapping.values()):
        raise ValueError(f"Two registered CAN interfaces must be up: {mapping}")
    frames, times = {}, {}
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind((mapping["follower"][0],))
        bus.settimeout(.2)
        end = time.monotonic() + 1
        while time.monotonic() < end:
            code, size, payload = struct.unpack("=IB3x8s", bus.recv(16))
            if code in FEEDBACK and size == 8:
                frames[code], times[code] = payload, time.monotonic()
                if len(frames) == len(FEEDBACK):
                    decode(frames)
    if ports() != mapping or len(times) != len(FEEDBACK) or time.monotonic()-min(times.values()) > .05:
        raise ValueError("Missing/stale CAN feedback or changed adapters")
    return dict(interfaces=mapping, **decode(frames))
