"""Recompute T3 train-threshold statistics with relative-diff <=0.10 subsets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DataArchive
from .repair_spl_v2 import custom_winrate, custom_delta
from .config import LABEL_COLUMN
import sys


def main():
    base = Path(__file__).resolve().parents[1] / "results/HAILI_Core12_SPL"
    run_dir = Path(json.loads((base/"latest.json").read_text(encoding="utf-8"))["dir"])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import resolve_dataset
    archive = DataArchive(resolve_dataset())
    id_all = archive.candidates("ID")
    sel = pd.read_csv(run_dir/"splits/selected_case_ids.csv")
    val_ids = set(sel.loc[sel.split.eq("validation"), "case_id"])
    val = id_all[id_all.case_id.isin(val_ids)].reset_index(drop=True)
    vp = pd.read_csv(run_dir/"predictions/validation_predictions.csv.gz")
    if len(vp) != len(val):
        raise RuntimeError("prediction/frame length mismatch")
    y = val[LABEL_COLUMN].to_numpy(int); g = val.case_id.to_numpy()
    ph = vp["score_isotonic"].to_numpy(float)
    ps = -val["sampson_rmse"].to_numpy(float)
    thr = float(json.loads((run_dir/"docs/protocol_revision_v2.json").read_text(encoding="utf-8"))["train_threshold"])
    rows, drows = [], []
    for kind in ("all", "sampson_close", "residual_matched", "hard_normal_looking"):
        r = custom_winrate(y, ph, g, val, kind, thr)
        r.update({"subset": kind, "method": "HAILI-Core12", "score_version": "isotonic",
                  "threshold_source": "TRAIN" if kind == "hard_normal_looking" else "relative_diff_0.10"})
        rows.append(r)
        rb = custom_winrate(y, ps, g, val, kind, thr)
        rb.update({"subset": kind, "method": "Sampson", "score_version": "raw_direction",
                   "threshold_source": "TRAIN" if kind == "hard_normal_looking" else "relative_diff_0.10"})
        rows.append(rb)
        d = custom_delta(y, ph, ps, g, val, kind, thr)
        d.update({"subset": kind, "comparison": "HAILI-Core12 - Sampson",
                  "score_version": "HAILI=isotonic, Sampson=raw_direction",
                  "threshold_source": "TRAIN" if kind == "hard_normal_looking" else "relative_diff_0.10"})
        drows.append(d)
    pd.DataFrame(rows).to_csv(run_dir/"metrics/T3_same_case_train_threshold.csv", index=False)
    pd.DataFrame(drows).to_csv(run_dir/"metrics/T3_paired_winrate_delta_train_threshold.csv", index=False)
    print(pd.DataFrame(drows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
