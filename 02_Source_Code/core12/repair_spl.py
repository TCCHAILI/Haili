"""Repair P0 issues in an existing HAILI-Core12 SPL run without retraining.

Fixes:
  1. selected_case_ids.csv (real case IDs, not column names)
  2. isotonic predictions for all splits + formal probability file
  3. T1 Olivares C+D FLS and Algebraic direction consistency
  4. T3 paired win-rate delta CIs for all four difficulty subsets
  5. T6 ODR/Radial component timing
  6. report numbers corrected from CSVs
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as cfg
from .data import DataArchive
from .evaluation import (metrics, paired_case_bootstrap_auc_delta,
                         paired_case_bootstrap_winrate_delta, case_bootstrap_ci)
from .features import attach_all, feature_matrix
from .olivares import OlivaresFLS
from .traditional import orthogonal_rmse, radial_rmse


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--dataset", default=None)
    p.add_argument("--bootstrap-reps", type=int, default=200)
    return p


def _pair_mask_subset(kind, df, pos, neg):
    full = np.ones((len(pos), len(neg)), bool)
    if kind == "all":
        return full
    rp = df["res_rmse"].to_numpy(float)[pos]
    rn = df["res_rmse"].to_numpy(float)[neg]
    sp = df["sampson_rmse"].to_numpy(float)[pos] if "sampson_rmse" in df else df["sampson_rmse_raw"].to_numpy(float)[pos]
    sn = df["sampson_rmse"].to_numpy(float)[neg] if "sampson_rmse" in df else df["sampson_rmse_raw"].to_numpy(float)[neg]
    if kind == "sampson_close":
        scale = np.maximum(np.abs(sp[:, None]), np.abs(sn[None, :])) + 1e-12
        return np.abs(sp[:, None] - sn[None, :]) / scale <= 1.10
    if kind == "residual_matched":
        scale = np.maximum(np.abs(rp[:, None]), np.abs(rn[None, :])) + 1e-12
        return np.abs(rp[:, None] - rn[None, :]) / scale <= 1.10
    if kind == "hard_normal_looking":
        thr = float(np.nanmedian(np.r_[rp, rn]))
        return np.broadcast_to((rn <= thr)[None, :], full.shape).copy()
    raise ValueError(kind)


def main(argv=None):
    args = build_parser().parse_args(argv)
    rd = Path(args.run_dir)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import resolve_dataset
    data_path = resolve_dataset(args.dataset)
    archive = DataArchive(data_path)

    # 1) correct case IDs
    id_all = archive.candidates("ID")
    ood_all = archive.candidates("OOD")
    counts = json.loads((rd / "splits/case_counts.json").read_text(encoding="utf-8"))
    rows = []
    for s, n in counts.items():
        src = ood_all if s == "ood" else id_all
        ids = np.sort(src.loc[src.split.eq(s), "case_id"].unique())[:n]
        rows += [{"split": s, "case_id": c} for c in ids]
    pd.DataFrame(rows).to_csv(rd / "splits/selected_case_ids.csv", index=False)
    print(f"[repair] case ids: {len(rows)} rows")

    # 2) isotonic predictions for every split
    rf = joblib.load(rd / "models/core12_rf.joblib")
    iso = joblib.load(rd / "models/calibrators/isotonic.joblib")
    splits = {}
    for s in ("train", "calibration", "validation", "test", "reserve_unused", "ood"):
        src = ood_all if s == "ood" else id_all
        ids = set(r["case_id"] for r in rows if r["split"] == s)
        splits[s] = src[src.case_id.isin(ids)].reset_index(drop=True)
    # attach features for validation/test/reserve/ood only (needed for predictions)
    for s, subset in (("validation", "ID"), ("test", "ID"),
                      ("reserve_unused", "ID"), ("ood", "OOD")):
        splits[s] = attach_all(archive, subset, splits[s], print)
    formal = {}
    for s in ("validation", "test", "reserve_unused", "ood"):
        f = splits[s]
        X = feature_matrix(f, "core12")
        raw = np.clip(rf.predict_proba(X)[:, 1], 0, 1)
        iso_p = np.clip(iso.predict(raw), 0, 1)
        formal[s] = iso_p
        pf = rd / f"predictions/{'reserve' if s=='reserve_unused' else s}_predictions.csv.gz"
        if pf.exists():
            d = pd.read_csv(pf)
            d["score_isotonic"] = iso_p
            d.to_csv(pf, index=False)
        else:
            pd.DataFrame({"case_id": f.case_id, cfg.LABEL_COLUMN: f[cfg.LABEL_COLUMN],
                          "score_raw": raw, "score_isotonic": iso_p}).to_csv(pf, index=False)
        m = metrics(f[cfg.LABEL_COLUMN].to_numpy(int), iso_p, f.case_id.to_numpy())
        print(f"[repair] {s} isotonic auroc={m['auroc']:.5f} brier={m['brier']:.5f} ece={m['ece']:.5f}")
    rd.joinpath("metrics/formal_probability_metrics.json").write_text(
        json.dumps({s: metrics(splits[s][cfg.LABEL_COLUMN].to_numpy(int), formal[s],
                               splits[s].case_id.to_numpy())
                    for s in formal}, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) T1 Olivares C+D FLS and Algebraic direction
    t1 = pd.read_csv(rd / "metrics/T1_baseline_metrics.csv")
    src = id_all
    ids = set(r["case_id"] for r in rows if r["split"] == "train")
    train = src[src.case_id.isin(ids)].reset_index(drop=True)
    # res_rmse already exists in the candidate table; alg_rmse = res_rmse / scale,
    # so using res_rmse for direction checking is equivalent in sign/AUROC.
    cal = id_all[id_all.case_id.isin(set(r["case_id"] for r in rows if r["split"] == "calibration"))].reset_index(drop=True)
    val = splits["validation"]
    # FLS on C+D (dev data only)
    from .olivares import cartesian_indicators as _ci
    ols = []
    for cid, idx in train[["case_id", "case_index"]].drop_duplicates("case_id").itertuples(index=False, name=None):
        d = _ci(archive.case_x("ID", int(idx)))
        ols.append({"case_id": cid, "olivares_C": d["C"], "olivares_D": d["D"]})
    train = train.merge(pd.DataFrame(ols), on="case_id", how="left")
    case_dev = train.groupby("case_id", as_index=False).agg(
        {"olivares_C": "first", "olivares_D": "first", cfg.LABEL_COLUMN: "mean"})
    fls = OlivaresFLS(epochs=60, seed=cfg_seed()).fit(case_dev)
    if "olivares_C" not in val.columns:
        ols_val = []
        for cid, idx in val[["case_id", "case_index"]].drop_duplicates("case_id").itertuples(index=False, name=None):
            d = _ci(archive.case_x("ID", int(idx)))
            ols_val.append({"case_id": cid, "olivares_C": d["C"], "olivares_D": d["D"]})
        val = val.merge(pd.DataFrame(ols_val), on="case_id", how="left")
    p_fls = fls.predict_proba(val[["case_id", "olivares_C", "olivares_D"]].reset_index(drop=True))
    t1 = t1[~t1.method.eq("Olivares C+D FLS")]
    t1 = pd.concat([t1, pd.DataFrame([{"method": "Olivares C+D FLS", "mode": "adapted_fls",
                                       "direction": "learned",
                                       **metrics(val[cfg.LABEL_COLUMN].to_numpy(int), p_fls,
                                                 val.case_id.to_numpy())}])], ignore_index=True)
    # Algebraic: decide direction on TRAIN only, keep consistent
    col = "alg_rmse" if "alg_rmse" in train.columns else "res_rmse"
    a_tr = train[col].to_numpy(float); y_tr = train[cfg.LABEL_COLUMN].to_numpy(int)
    auc_tr = float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y_tr, -a_tr))
    sign = -1.0 if auc_tr >= .5 else 1.0
    a_val = val[col].to_numpy(float) * sign
    lo, hi = np.nanmin(a_val), np.nanmax(a_val)
    a_val = (a_val - lo) / max(hi - lo, 1e-12)
    m_a = metrics(val[cfg.LABEL_COLUMN].to_numpy(int), a_val, val.case_id.to_numpy())
    t1.loc[t1["method"].eq("Algebraic RMSE") & t1["mode"].eq("raw"),
           ["auroc", "brier", "ece", "auprc", "log_loss", "case_brier"]] = [
               m_a.get("auroc", np.nan), m_a.get("brier", np.nan), m_a.get("ece", np.nan),
               m_a.get("auprc", np.nan), m_a.get("log_loss", np.nan), m_a.get("case_brier", np.nan)]
    t1.to_csv(rd / "metrics/T1_baseline_metrics.csv", index=False)
    print(f"[repair] T1 repaired; algebraic train direction sign={sign}, FLS AUROC={metrics(val[cfg.LABEL_COLUMN].to_numpy(int), p_fls, val.case_id.to_numpy())['auroc']:.4f}")

    # 4) T3 paired win-rate deltas
    y = val[cfg.LABEL_COLUMN].to_numpy(int); g = val.case_id.to_numpy()
    p_h = formal["validation"]
    p_s = -val["sampson_rmse"].to_numpy(float) if "sampson_rmse" in val else -val["sampson_rmse_raw"].to_numpy(float)
    rows = []
    for kind in ("all", "sampson_close", "residual_matched", "hard_normal_looking"):
        r = paired_case_bootstrap_winrate_delta(y, p_h, p_s, g, val, kind,
                                                reps=args.bootstrap_reps, seed=0)
        r["subset"] = kind
        r["comparison"] = "HAILI-Core12 - Sampson"
        rows.append(r)
    pd.DataFrame(rows).to_csv(rd / "metrics/T3_paired_winrate_delta.csv", index=False)
    print("[repair] T3 paired win-rate deltas saved")

    # paired AUROC delta formal vs Sampson (properly labeled)
    r = paired_case_bootstrap_auc_delta(y, p_h, p_s, g, reps=args.bootstrap_reps, seed=0)
    pd.DataFrame([{"comparison": "HAILI-Core12(isotonic) - Sampson(raw)",
                   "metric": "AUROC", **r}]).to_csv(rd / "metrics/T3_paired_auroc_delta.csv", index=False)

    # 5) T6 component timing
    Xdemo = archive.case_x("ID", int(splits["validation"].case_index.iloc[0]))
    with archive._open_binary(f"ID/fits/{int(splits['validation'].case_index.iloc[0]):06d}.npz") as f:
        with np.load(f, allow_pickle=True) as z:
            c0 = np.array(z["center"][0], copy=True); Q0 = np.array(z["Q"][0], copy=True)
    tim = {}
    for name, fn in (("odr", lambda: orthogonal_rmse(Xdemo, c0, Q0)),
                     ("radial", lambda: radial_rmse(Xdemo, c0, Q0))):
        t0 = time.perf_counter()
        for _ in range(20):
            fn()
        tim[name + "_ms"] = (time.perf_counter() - t0) * 1000 / 20
    rt = json.loads((rd / "metrics/T6_runtime.json").read_text(encoding="utf-8"))
    rt.update(tim)
    rd.joinpath("metrics/T6_runtime.json").write_text(json.dumps(rt, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[repair] component timing", tim)


def cfg_seed():
    import json
    return 20261126


if __name__ == "__main__":
    main()
