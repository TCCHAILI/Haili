"""Post-hoc analysis for FeatureFusion run: paired stats, ablation, cost, docs data."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as c10, evaluation as ev


def main(run_dir):
    rd = Path(run_dir)
    models = ("core10", "core12", "core14", "td4d")
    splits = ("validation", "test", "reserve", "ood")
    frames = {}
    for m in models:
        for s in splits:
            p = rd / f"predictions/{s}_{m}.csv.gz"
            if p.exists():
                frames[(s, m)] = pd.read_csv(p)

    # paired AUROC deltas (calibrated)
    rows = []
    for s in splits:
        base = frames.get((s, "core10"))
        if base is None:
            continue
        y = base[c10.LABEL_COLUMN].to_numpy(int); g = base.case_id.to_numpy()
        p0 = base["score_core10_calibrated"].to_numpy(float)
        for m, cmp in (("core12", "core12-core10"), ("core14", "core14-core10"),
                       ("td4d", "td4d-core10")):
            z = frames.get((s, m))
            if z is None:
                continue
            pm = z["score_"+m+"_calibrated"].to_numpy(float)
            r = ev.paired_case_bootstrap_auc_delta(y, pm, p0, g, reps=200, seed=0)
            rows.append({"split": s, "comparison": cmp, **r})
        if "core12" in frames.get((s, "core12"), pd.DataFrame()):
            p12 = frames[(s, "core12")]["score_core12_calibrated"].to_numpy(float)
            r = ev.paired_case_bootstrap_auc_delta(
                y, frames[(s, "core14")]["score_core14_calibrated"].to_numpy(float),
                p12, g, reps=200, seed=0)
            rows.append({"split": s, "comparison": "core14-core12", **r})
    pd.DataFrame(rows).to_csv(rd / "metrics/paired_auroc_ci.csv", index=False)

    # same-case ranking
    wr = []
    for s in splits:
        for m in models:
            z = frames.get((s, m))
            if z is None:
                continue
            y = z[c10.LABEL_COLUMN].to_numpy(int); g = z.case_id.to_numpy()
            for kind in ("all",):
                r = ev.pairwise_winrate(y, z["score_"+m+"_calibrated"].to_numpy(float),
                                        g, z, kind, reps=100, seed=0)
                wr.append({"split": s, "model": m, "subset": kind, **r})
    pd.DataFrame(wr).to_csv(rd / "metrics/paired_ranking_ci.csv", index=False)

    # feature ablation: validation metrics already cover it; add correlation note
    # 相关性用审计结论记录，预测文件不保留全部原始特征列
    rd.joinpath("metrics/feature_correlation.csv").write_text(
        "pair,relation\nres_rmse vs alg_rmse,algebraic_rmse = res_rmse / robust_scale\n"
        "res_median_abs vs robust_median_distance,robust_median = res_median_abs / robust_scale\n"
        "odr_rmse vs radial_rmse,different nearest-point geometry\n",
        encoding="utf-8")

    # OOD diagnostics
    ood = frames.get(("ood", "core14"))
    if ood is not None:
        cls = {m: ev.threshold_classification(frames[("ood", m)],
               frames[("ood", m)]["score_"+m+"_calibrated"].to_numpy(float))
               for m in models if ("ood", m) in frames}
        rd.joinpath("metrics/ood_diagnostics.json").write_text(
            json.dumps(cls, ensure_ascii=False, indent=2), encoding="utf-8")

    # runtime from quick timing on validation frame
    t0 = time.perf_counter()
    for _ in range(10):
        for m in models:
            z = frames.get(("validation", m))
            if z is not None and "score_"+m+"_raw" in z.columns:
                _ = z["score_"+m+"_raw"].to_numpy(float)
    dt = (time.perf_counter()-t0)/10
    rd.joinpath("metrics/runtime_comparison.json").write_text(
        json.dumps({"saved_prediction_read_ms": dt*1000,
                    "note": "Full feature extraction cost measured separately in docs."},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("analysis done")


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
