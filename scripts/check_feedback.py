"""Compare raw Piper-X feedback with the uncalibrated URDF. Never open a bus."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from piper_llm.piperx import PiperX, LIMITS, URDF_SHA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    rows = np.load(args.samples, allow_pickle=False)
    if rows.ndim != 2 or rows.shape[1] != 13 or not np.isfinite(rows).all():
        raise ValueError("Expected finite [joint_rad x6, opening_m, flange_xyz, rpy] rows")
    kin = PiperX(0.12)
    errors, angles = [], []
    for row in rows:
        errors.append(np.linalg.norm(kin.tool_point(row[:6], -0.12) - row[7:10]))
        rot = kin.data.site_xmat[kin.site].reshape(3, 3)
        angles.append((Rotation.from_matrix(rot).inv() * Rotation.from_euler("xyz", row[10:])).magnitude())
    q = rows[:, :6]
    stats = dict(urdf=URDF_SHA, n=len(rows), percentiles=[50, 95, 100],
                 position_mm=np.percentile(np.array(errors)*1000, [50, 95, 100]).tolist(),
                 rotation_deg=np.percentile(np.rad2deg(angles), [50, 95, 100]).tolist(),
                 outside_historical_limits=((q < LIMITS[:, 0]) | (q > LIMITS[:, 1])).sum(0).tolist(),
                 opening_mm=np.percentile(rows[:, 6] * 1000, [0, 100]).tolist())
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
