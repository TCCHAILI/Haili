"""Verify the self-contained HAILI-Core12 archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01_Source_Code"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-hashes", action="store_true")
    p.add_argument("--sample-hashes", type=int, default=0)
    args = p.parse_args()

    report = {"status": "running", "checks": [], "root": str(ROOT)}
    def add(name, ok, detail=""):
        report["checks"].append({"check": name, "passed": bool(ok), "detail": str(detail)})

    idx_path = ROOT / "FILE_INDEX.csv"
    add("file_index_exists", idx_path.exists(), idx_path)
    if idx_path.exists():
        idx = pd.read_csv(idx_path)
        targets = idx[idx["relative_path"].astype(str).str.len() > 0]
        if args.sample_hashes and not args.skip_hashes:
            targets = targets.sample(min(args.sample_hashes, len(targets)), random_state=20261126)
        bad = []
        if not args.skip_hashes:
            for _, r in targets.iterrows():
                f = ROOT / str(r["relative_path"])
                if not f.exists() or sha256(f) != str(r["sha256"]):
                    bad.append(str(r["relative_path"]))
        add("sha256_matches_file_index", len(bad) == 0, f"checked={len(targets)} bad={len(bad)}")

    data = ROOT / "01_Raw_Data/extracted/20261124_102052_a65391"
    add("raw_data_exists", data.exists(), data)
    if data.exists():
        id_tab = data / "ID/tables/eligible_candidates.csv.gz"
        ood_tab = data / "OOD/tables/eligible_candidates.csv.gz"
        id_df = pd.read_csv(id_tab)
        ood_df = pd.read_csv(ood_tab)
        id_cases = int(id_df["case_id"].nunique())
        ood_cases = int(ood_df["case_id"].nunique())
        add("id_cases_24000", id_cases == 24000, id_cases)
        add("ood_cases_3000", ood_cases == 3000, ood_cases)
        counts = id_df.groupby("split")["case_id"].nunique().to_dict()
        expected = {"train": 14400, "calibration": 2400, "validation": 2400,
                    "test": 2400, "reserve_unused": 2400}
        add("split_case_counts", counts == expected, counts)

    schema = json.loads((ROOT / "04_Features/feature_schema.json").read_text(encoding="utf-8"))
    features = schema["formal_features"] if isinstance(schema, dict) else schema
    expected_features = ["res_rmse", "res_median_abs", "res_p90_abs", "res_tail_ratio",
                         "center_offset_ratio", "axis_ratio_fit", "dir_resultant", "dir_isotropy",
                         "dir_pair_cos_p90", "dir_nn_angle_p90", "odr_rmse", "radial_rmse"]
    add("core12_feature_order", features == expected_features, features)

    rf = joblib.load(ROOT / "03_Models/Core12_RF/core12_rf.joblib")
    sig = joblib.load(ROOT / "03_Models/Calibrators/sigmoid.joblib")
    iso = joblib.load(ROOT / "03_Models/Calibrators/isotonic.joblib")
    p = rf.predict_proba(np.zeros((2, 12), dtype=float))[:, 1]
    add("rf_loads_and_predicts_12d", p.shape == (2,), p.tolist())
    add("sigmoid_loads", hasattr(sig, "predict_proba"), type(sig).__name__)
    add("isotonic_loads", hasattr(iso, "predict"), type(iso).__name__)

    for split in ("VALIDATION", "TEST", "RESERVE", "OOD"):
        f = ROOT / f"05_Predictions/{split}/predictions.csv.gz"
        df = pd.read_csv(f)
        add(f"{split}_prediction_columns", all(c in df.columns for c in
            ("case_id", "candidate_id", "fitter", "reliable_label",
             "score_raw", "score_sigmoid", "score_isotonic", "score_formal")), len(df))
        chosen = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["formal_probability"]
        add(f"{split}_score_formal_matches", np.allclose(df["score_formal"], df[f"score_{chosen}"], atol=1e-12), chosen)

    required_metrics = ["T1_classical_baselines.csv", "T1_probability_baselines.csv",
                        "T2_group_ablation.csv", "T2_feature_ablation.csv",
                        "T2_paired_statistics.csv", "T3_same_case.csv", "T3_paired_bootstrap.csv",
                        "T4_calibration.csv", "T5_existing_split_comparison.csv",
                        "T6_fitter_stratified.csv", "T6_runtime.json", "FINAL_AUDIT.csv"]
    found = [f.name for f in (ROOT / "02_Experiments").rglob("*") if f.is_file()]
    missing = [m for m in required_metrics if m not in found]
    add("key_metrics_present", not missing, missing)

    report["status"] = "COMPLETE" if all(c["passed"] for c in report["checks"]) else "INCOMPLETE"
    (ROOT / "04_Validation/validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": report["checks"]}, ensure_ascii=False, indent=2))
    if report["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
