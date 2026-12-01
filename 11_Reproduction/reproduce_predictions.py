"""Reload archived Core12 models and reproduce predictions on archived raw data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_Source_Code"))

from core12.data import DataArchive
from core12.features import CORE12_FEATURES, compute_row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="VALIDATION")
    p.add_argument("--case-limit", type=int, default=5)
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    schema = json.loads((ROOT / "04_Features/feature_schema.json").read_text(encoding="utf-8"))
    features = schema["formal_features"] if isinstance(schema, dict) else schema
    if list(features) != list(CORE12_FEATURES):
        raise RuntimeError("archived feature order does not match source code")

    data = DataArchive(ROOT / "01_Raw_Data/extracted/20261124_102052_a65391")
    saved = pd.read_csv(ROOT / f"05_Predictions/{args.split}/predictions.csv.gz")
    case_ids = list(dict.fromkeys(saved["case_id"].astype(str).tolist()))[:args.case_limit]
    candidates = data.candidates("ID", eligible_only=True)
    candidates = candidates[candidates["case_id"].astype(str).isin(case_ids)].reset_index(drop=True)

    rows = []
    for cid in sorted(candidates["case_index"].unique()):
        X = data.case_x("ID", int(cid))
        with data._open_binary(f"ID/fits/{int(cid):06d}.npz") as f:
            with np.load(f, allow_pickle=True) as z:
                fitters = np.array(z["fitters"], copy=True)
                centers = np.array(z["center"], copy=True)
                Qs = np.array(z["Q"], copy=True)
        for r in candidates[candidates.case_index.eq(cid)].itertuples(index=False):
            j = int(np.flatnonzero(fitters == r.fitter)[0])
            vals = compute_row(X, centers[j], Qs[j])
            rows.append({"case_id": str(r.case_id), "fitter": str(r.fitter),
                         **{c: float(vals[c]) for c in features}})
    recomputed = pd.DataFrame(rows)

    rf = joblib.load(ROOT / "03_Models/Core12_RF/core12_rf.joblib")
    sig = joblib.load(ROOT / "03_Models/Calibrators/sigmoid.joblib")
    iso = joblib.load(ROOT / "03_Models/Calibrators/isotonic.joblib")
    Xm = recomputed[features].to_numpy(float)
    raw = np.clip(rf.predict_proba(Xm)[:, 1], 0.0, 1.0)
    s = np.clip(sig.predict_proba(Xm)[:, 1], 0.0, 1.0)
    i = np.clip(iso.predict(raw), 0.0, 1.0)
    recomputed["score_raw"] = raw
    recomputed["score_sigmoid"] = s
    recomputed["score_isotonic"] = i

    merged = recomputed.merge(
        saved[["case_id", "fitter", "score_raw", "score_sigmoid", "score_isotonic", "score_formal"]],
        on=["case_id", "fitter"], suffixes=("_new", "_saved"), how="inner")
    diffs = {v: float(np.max(np.abs(merged[f"score_{v}_new"] - merged[f"score_{v}_saved"])))
             for v in ("raw", "sigmoid", "isotonic")}
    out = Path(args.output_dir) if args.output_dir else (ROOT / "09_Validation/Model_Consistency")
    out.mkdir(parents=True, exist_ok=True)
    recomputed.to_csv(out / "recomputed_predictions.csv.gz", index=False)
    (out / "prediction_reproduction.json").write_text(json.dumps({
        "split": args.split, "n_cases": len(case_ids), "n_candidates": len(merged),
        "max_abs_diff": diffs, "passed": bool(max(diffs.values()) < 1e-6)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n_candidates": len(merged), "max_abs_diff": diffs}, ensure_ascii=False, indent=2))
    if max(diffs.values()) >= 1e-6:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
