"""Evaluate saved FeatureFusion run from predictions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import config as c10, evaluation as ev


def evaluate_run(run_dir, dataset=None):
    rd = Path(run_dir)
    out = {}
    preds = sorted(rd.glob("predictions/validation_*.csv.gz"))
    for p in preds:
        df = pd.read_csv(p)
        model = p.stem.replace("validation_", "")
        y = df[c10.LABEL_COLUMN].to_numpy(int); g = df.case_id.to_numpy()
        for kind in ("raw", "calibrated"):
            col = f"score_{model}_{kind}"
            if col not in df.columns:
                continue
            m = ev.metrics(y, df[col].to_numpy(float), g)
            lo, hi, _ = ev.case_bootstrap_ci(y, df[col].to_numpy(float), g, reps=200, seed=0)
            m.update(auroc_ci_lo=lo, auroc_ci_hi=hi)
            out[f"{model}_{kind}"] = m
    print(json.dumps({"run_dir": str(rd), "validation": out}, ensure_ascii=False, indent=2))
