"""Paths for the local Uinta replication. Inputs and regression data are read-only."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "inputs"
BUILD = Path(os.environ.get("UINTA_OUT", ROOT / "build")).resolve()
if any(p == BUILD or p in BUILD.parents for p in (B, ROOT / "reference")):
    raise ValueError("Select a separate output directory.")
OUT = BUILD / "fits"
REVIEW = BUILD / "sensitivity"
FIG = BUILD / "figures"
S = B / "gcm-informed-west12-v1"
Q = B / "manuscript/reproducibility/four_case"
for folder in (OUT, REVIEW, FIG):
    folder.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(BUILD / "jit"))
os.environ.setdefault("MPLCONFIGDIR", str(BUILD / "mpl"))
