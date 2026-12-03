"""Self-contained path resolution for the portable HAILI12 folder.

The folder can be moved anywhere. Data are discovered relative to this folder
(<HAILI12>/data/20261124_102052_a65391 or ../20261124_102052_a65391), or via
--dataset / HAILI_DATASET environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_NAME = "20261124_102052_a65391"


def resolve_dataset(explicit=None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
        raise FileNotFoundError(f"dataset not found: {p}")
    env = os.environ.get("HAILI_DATASET")
    if env:
        p = Path(env)
        if p.exists():
            return p
        raise FileNotFoundError(f"HAILI_DATASET not found: {p}")
    candidates = [
        ROOT / "data" / DATA_NAME,
        ROOT / DATA_NAME,
        ROOT.parent / DATA_NAME,
        ROOT.parent / "data" / DATA_NAME,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Cannot locate {DATA_NAME}. Put it under HAILI12/data/ or pass --dataset <path>."
    )


def results_root(name: str) -> Path:
    return ROOT / "results" / name
