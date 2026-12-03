"""Recompute key experiment metrics from archived per-candidate predictions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01_Source_Code"))
from core12.evaluation import ece, metrics


def paired_case_brier(y, a, b, g, reps, seed=20261126):
    y = np.asarray(y, float); a = np.asarray(a, float); b = np.asarray(b, float); g = np.asarray(g)
    ids = np.unique(g)
    d = np.array([np.mean((y[g == k] - a[g == k]) ** 2) -
                  np.mean((y[g == k] - b[g == k]) ** 2) for k in ids])
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(reps)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


def same_case_win_rate(y, score, groups):
    y = np.asarray(y, int); score = np.asarray(score, float); groups = np.asarray(groups)
    vals = []
    for cid in np.unique(groups):
        idx = np.flatnonzero(groups == cid)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if not len(pos) or not len(neg):
            continue
        d = score[pos][:, None] - score[neg][None, :]
        vals.append(np.mean(np.where(d > 1e-12, 1.0, np.where(d < -1e-12, 0.0, 0.5))))
    return float(np.mean(vals)) if vals else np.nan


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=5000)
    args = p.parse_args()
    out = {"status": "running", "checks": []}
    def add(name, ok, detail=""):
        out["checks"].append({"check": name, "passed": bool(ok), "detail": str(detail)})

    # Formal metrics from predictions
    t5 = pd.read_csv(next((ROOT / "02_Experiments").rglob("T5_existing_split_comparison.csv")))
    split_map = {"VALIDATION": "validation", "TEST": "test", "RESERVE": "reserve", "OOD": "ood"}
    for s, key in split_map.items():
        df = pd.read_csv(ROOT / f"05_Predictions/{s}/predictions.csv.gz")
        m = metrics(df.reliable_label.to_numpy(int), df.score_formal.to_numpy(float), df.case_id.to_numpy())
        ref = t5[(t5.split.eq(key)) & (t5.score_version.eq("isotonic"))]
        ok = len(ref) == 1 and abs(float(ref.auroc.iloc[0]) - m["auroc"]) < 1e-9 and \
             abs(float(ref.case_brier.iloc[0]) - m["case_brier"]) < 1e-9
        add(f"{s}_formal_metrics_match", ok, {"auroc": m["auroc"], "case_brier": m["case_brier"]})

    # T2 paired Brier deltas
    pdir = ROOT / "05_Predictions/Ablation_Predictions"
    full = pd.read_csv(pdir / "full_validation.csv.gz").set_index("candidate_id").sort_index()
    stored = pd.read_csv(next((ROOT / "02_Experiments").rglob("T2_paired_statistics.csv")))
    groups = ["w/o Residual4", "w/o Geometry2", "w/o Coverage4", "w/o Distance2"]
    y = full.reliable_label.to_numpy(int); g = full.case_id.to_numpy()
    for name in groups:
        f = pdir / (name.replace(" ", "_").replace("/", "_") + "_validation.csv.gz")
        if not f.exists():
            matches = list(pdir.glob(f"*{name.split()[-1]}*_validation.csv.gz"))
            if not matches:
                add(f"T2_{name}_found", False, str(f))
                continue
            f = matches[0]
        z = pd.read_csv(f).set_index("candidate_id").sort_index()
        delta, lo, hi = paired_case_brier(y, z.score.to_numpy(float), full.score.to_numpy(float), g, args.reps)
        ref = stored[(stored.config.eq(name)) & (stored.metric.eq("case_brier"))]
        ok = len(ref) == 1 and abs(float(ref.delta_vs_full_ablation_rf.iloc[0]) - delta) < 1e-5
        add(f"T2_{name}_brier_delta_match", ok, {"recomputed": delta, "ci": [lo, hi]})

    # T3 all-subset win rate for validation
    val = pd.read_csv(ROOT / "05_Predictions/VALIDATION/predictions.csv.gz").set_index("candidate_id")
    base = pd.read_csv(ROOT / "05_Predictions/Classical_Baselines/validation_baseline_predictions.csv.gz").set_index("candidate_id")
    common = val.index.intersection(base.index)
    v = val.loc[common]; b = base.loc[common]
    wr = same_case_win_rate(v.reliable_label.to_numpy(int), v.score_formal.to_numpy(float), v.case_id.to_numpy())
    t3 = pd.read_csv(next((ROOT / "02_Experiments").rglob("T3_same_case.csv")))
    ref = t3[(t3.split.eq("validation")) & (t3.subset.eq("all")) & (t3.method.eq("HAILI-Formal"))]
    ok = len(ref) == 1 and abs(float(ref.win_rate.iloc[0]) - wr) < 1e-9
    add("T3_validation_all_win_rate_match", ok, {"recomputed": wr})

    out["status"] = "COMPLETE" if all(c["passed"] for c in out["checks"]) else "INCOMPLETE"
    (ROOT / "04_Validation/Reproduction_Tests/recomputed_experiments.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if out["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
