"""Run with the sibling project's PyArrow interpreter. Read a single sealed source."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

source = (Path("../piperx-data-to-policy/data/collection/milk_v1/red") /
          "milk_red_20261214-20-27-09-806492/data/chunk-000/file-000.parquet")
data = pq.read_table(source, columns=["observation.state","observation.eef_pose"])
rows = np.column_stack([np.array(data[k].to_pylist()) for k in data.column_names])
if rows.shape != (21577,13):
    raise ValueError("Unexpected red collection batch")
Path("out").mkdir(exist_ok=True)
np.save("out/red_feedback.npy",rows)
