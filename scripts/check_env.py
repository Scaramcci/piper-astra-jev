"""Offline environment checks for notebook 01. Never construct Arm or start streams."""
import importlib
import json
import os
import platform
from importlib.metadata import version
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import httpx
import numpy as np
import torch
import torchvision

from piper_llm.config import ArmConfig
from piper_llm.deciders import Astra
from piper_llm.kinematics import Kinematics, MJCF
from piper_llm.safety import Governor
from piper_llm.skills import PICK_PLACE_SKILLS


def check_astra():
    # Replace the HTTP boundary before constructing a request, even with a key in the shell.
    mock = {"skill": "approach_target", "note": "offline test"}
    reply = {"status": "completed", "output": [{"type": "message", "content": [
        {"type": "output_text", "text": json.dumps(mock)}]}]}
    response = httpx.Response(200, request=httpx.Request("POST", "https://mock.invalid"), json=reply)
    with patch.dict(os.environ, OPENAI_API_KEY="mock"), patch(
        "piper_llm.deciders.httpx.post", return_value=response
    ) as post:
        d = Astra().choose({}, PICK_PLACE_SKILLS, "test", {"scene": np.zeros((8, 8, 3), np.uint8)})
        post.assert_called_once()
        content = post.call_args.kwargs["json"]["input"][0]["content"]
        assert content[-1]["image_url"].startswith("data:image/png;base64,")
        assert d.skill == mock["skill"]
        assert not Governor().check_precondition(d.skill, {"target_xy": None})[0]
    print("Astra mock + missing target rejection OK")


def main():
    print(platform.python_version(), platform.system())
    for module in (
        "piper_control.piper_connect", "piper_control.piper_interface", "piper_control.piper_init",
        "piper_sdk", "can", "pyrealsense2", "cv2", "mujoco", "trimesh", "scipy", "dotenv",
        "transformers", "accelerate", "jupyterlab", "piper_llm.camera", "piper_llm.task",
        "piper_llm.record", "piper_llm.perception",
    ):
        importlib.import_module(module)
    for package in ("torch", "torchvision", "transformers", "mujoco", "opencv-python",
                    "pyrealsense2", "piper-sdk", "piper-control", "jupyterlab"):
        print(package, version(package))
    kin = Kinematics(str(MJCF))
    q = np.asarray(ArmConfig().home_joints)
    pose = kin.tool_pose(q)
    assert np.isfinite(pose).all() and kin.model.nmesh > 0 and np.linalg.norm(pose[:3]) > 0.1
    target = pose[:3] + [0.005, 0, 0]
    solution, _ = kin.ik(target, pose[3], q)
    error = np.linalg.norm(kin.tool_pose(solution)[:3] - target)
    print(f"PiPER MJCF: {kin.model.nmesh} meshes, IK error {error * 1000:.3f} mm")
    assert error < 0.001
    check_astra()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    print(torch.cuda.get_device_name(), "torch CUDA", torch.version.cuda)
    x = torch.ones((128, 128), device="cuda")
    assert (x @ x == 128).all()
    boxes = torch.tensor([[0., 0., 5., 5.], [0., 0., 5., 5.]], device="cuda")
    assert torchvision.ops.nms(boxes, x[0, :2], 0.5).numel() == 1
    print("CUDA matmul + torchvision NMS OK")


if __name__ == "__main__":
    main()
