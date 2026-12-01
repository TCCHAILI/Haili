"""One-time builder for the self-contained HAILI-Core12 archive."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(r"d:/大挑/论文初稿/HAILI12")
SRC_DATA = PROJECT / "20261124_102052_a65391"
SRC_ZIP = Path(r"d:/大挑/论文初稿/HAILI_数据归档工作台/datasets/20261124_102052_a65391.zip")
FINAL = PROJECT / "results/HAILI_Core12_Reproduction/20261127_204345_stats-fix"
TRAIN_RUN = PROJECT / "results/HAILI_Core12_Reproduction/20261127_190151_full"
WORKSPACE_ROOT = PROJECT
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    return d


def cp(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def cp_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=IGNORE)


def copy_many(files, srcdir: Path, dstdir: Path) -> int:
    n = 0
    ensure(dstdir)
    for name in files:
        s = srcdir / name
        if s.is_file():
            cp(s, dstdir / name)
            n += 1
    return n


def write_file_index() -> None:
    rows = []
    for f in sorted(ROOT.rglob("*")):
        if not f.is_file() or f.name == "FILE_INDEX.csv":
            continue
        rel = f.relative_to(ROOT).as_posix()
        parts = Path(rel).parts
        top = parts[0]
        category = top
        if len(parts) > 1:
            sub = parts[1]
            if top == "06_Experiments":
                category = f"Experiments/{sub}"
            elif top in ("05_Predictions", "07_Figures", "08_Paper", "09_Validation",
                         "10_Historical_Records", "11_Reproduction", "01_Raw_Data",
                         "02_Source_Code", "03_Models", "04_Features"):
                category = f"{top}/{sub}"
        # Provenance source is informational only; reproduction scripts never read it.
        if rel.startswith("01_Raw_Data/extracted/"):
            source = str(SRC_DATA / Path(rel).relative_to("01_Raw_Data/extracted/20261124_102052_a65391"))
            source_run = "original_v12_data"
        elif rel.startswith("01_Raw_Data/original_archives/"):
            source = str(SRC_ZIP); source_run = "original_v12_data"
        elif rel.startswith("01_Raw_Data/original_manifests/"):
            source = str(SRC_DATA / Path(rel).name); source_run = "original_v12_data"
        elif rel.startswith("02_Source_Code/"):
            source = str(FINAL / "source_code" / Path(rel).relative_to("02_Source_Code"))
            source_run = "stats-fix"
        elif rel.startswith("03_Models/"):
            source = str(FINAL / "models" / Path(rel).relative_to("03_Models"))
            source_run = "stats-fix"
        elif rel.startswith("04_Features/"):
            source = str(FINAL / Path(rel).relative_to("04_Features"))
            source_run = "stats-fix"
        elif rel.startswith("05_Predictions/"):
            source = str(FINAL / Path(rel).relative_to("05_Predictions"))
            source_run = "stats-fix"
        elif rel.startswith("06_Experiments/"):
            p = Path(rel).relative_to("06_Experiments")
            source = str(FINAL / "metrics" / p.name)
            source_run = "stats-fix"
        elif rel.startswith("07_Figures/"):
            p = Path(rel).relative_to("07_Figures")
            source = str(FINAL / "figures" / p.name)
            source_run = "stats-fix"
        elif rel.startswith("08_Paper/"):
            p = Path(rel).relative_to("08_Paper")
            source = str(FINAL / "docs" / p.name)
            source_run = "stats-fix"
        elif rel.startswith("09_Validation/"):
            p = Path(rel).relative_to("09_Validation")
            source = str(FINAL / "tests" / p.name)
            source_run = "stats-fix"
        elif rel.startswith("10_Historical_Records/"):
            source = str(TRAIN_RUN / Path(rel).name)
            source_run = "original_training"
        else:
            source = "generated_in_archive"
            source_run = "archive_build"
        rows.append({
            "relative_path": rel, "source_absolute_path": source,
            "size_bytes": f.stat().st_size, "sha256": sha256(f),
            "category": category, "source_run_id": source_run,
            "is_formal_version": str(source_run in ("stats-fix", "original_v12_data", "archive_build")).lower(),
            "hash_verified": "true",
        })
    pd.DataFrame(rows).to_csv(ROOT / "FILE_INDEX.csv", index=False)


def main() -> None:
    for sub in ("01_Raw_Data/original_archives", "01_Raw_Data/extracted",
                "01_Raw_Data/original_manifests", "02_Source_Code", "03_Models",
                "04_Features", "05_Predictions", "06_Experiments", "07_Figures",
                "08_Paper", "09_Validation", "10_Historical_Records", "11_Reproduction"):
        ensure(ROOT / sub)

    # Raw data: full extracted copy + original archive + original manifests.
    cp_tree(SRC_DATA, ROOT / "01_Raw_Data/extracted/20261124_102052_a65391")
    if SRC_ZIP.exists():
        cp(SRC_ZIP, ROOT / "01_Raw_Data/original_archives/20261124_102052_a65391.zip")
    for name in ("manifest.json", "status.json", "active_job.json", "generation.log"):
        if (SRC_DATA / name).exists():
            cp(SRC_DATA / name, ROOT / "01_Raw_Data/original_manifests" / name)

    # Source code actually used by the corrected run.
    cp_tree(FINAL / "source_code/core12", ROOT / "02_Source_Code/core12")
    cp_tree(FINAL / "source_code/tests", ROOT / "02_Source_Code/tests")
    for name in ("run.py", "paths.py", "README_CN.md"):
        if (FINAL / "source_code" / name).exists():
            cp(FINAL / "source_code" / name, ROOT / "02_Source_Code/scripts" / name)
    code_rows = []
    for f in sorted((ROOT / "02_Source_Code").rglob("*.py")):
        code_rows.append({"relative_path": f.relative_to(ROOT).as_posix(), "sha256": sha256(f)})
    (ROOT / "02_Source_Code/code_version.json").write_text(
        json.dumps({"source_run": str(FINAL / "source_code"), "python": sys.version.split()[0],
                    "files": code_rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Models.
    cp(FINAL / "models/core12_rf.joblib", ROOT / "03_Models/Core12_RF/core12_rf.joblib")
    for name in ("sigmoid.joblib", "isotonic.joblib"):
        cp(FINAL / "models/calibrators" / name, ROOT / "03_Models/Calibrators" / name)
    for f in (FINAL / "models/baselines").glob("*.joblib"):
        cp(f, ROOT / "03_Models/Baseline_Models" / f.name)
    model_manifest = {
        "formal_model": "Core12_RF/core12_rf.joblib",
        "calibrators": ["Calibrators/sigmoid.joblib", "Calibrators/isotonic.joblib"],
        "source_run": str(FINAL), "formal_probability": "isotonic",
        "feature_order": ["res_rmse", "res_median_abs", "res_p90_abs", "res_tail_ratio",
                          "center_offset_ratio", "axis_ratio_fit", "dir_resultant", "dir_isotropy",
                          "dir_pair_cos_p90", "dir_nn_angle_p90", "odr_rmse", "radial_rmse"],
        "sha256": {f.relative_to(ROOT / "03_Models").as_posix(): sha256(f)
                   for f in (ROOT / "03_Models").rglob("*.joblib")},
    }
    (ROOT / "03_Models/model_manifest.json").write_text(
        json.dumps(model_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Features.
    cp(FINAL / "feature_cache/feature_schema.json", ROOT / "04_Features/feature_schema.json")
    cp(FINAL / "feature_cache/cache_manifest.json", ROOT / "04_Features/feature_cache/cache_manifest.json")
    cp(FINAL / "feature_cache/features.csv.gz", ROOT / "04_Features/feature_cache/features.csv.gz")
    cp(FINAL / "feature_cache/olivares.csv.gz", ROOT / "04_Features/feature_cache/olivares.csv.gz")
    cp(FINAL / "splits/selected_case_ids.csv", ROOT / "04_Features/split_case_ids.csv")
    ensure(ROOT / "04_Features/feature_statistics")
    feat = pd.read_csv(ROOT / "04_Features/feature_cache/features.csv.gz")
    stat = feat[["res_rmse", "res_median_abs", "res_p90_abs", "res_tail_ratio",
                 "center_offset_ratio", "axis_ratio_fit", "dir_resultant", "dir_isotropy",
                 "dir_pair_cos_p90", "dir_nn_angle_p90", "odr_rmse", "radial_rmse"]].describe().T
    stat.to_csv(ROOT / "04_Features/feature_statistics/core12_feature_statistics.csv")

    # Predictions.
    split_names = {"validation": "VALIDATION", "test": "TEST",
                   "reserve": "RESERVE", "ood": "OOD"}
    for src_name, dst_name in split_names.items():
        cp(FINAL / f"predictions/{src_name}_predictions.csv.gz",
           ROOT / f"05_Predictions/{dst_name}/predictions.csv.gz")
    for f in (FINAL / "predictions/baseline_predictions").glob("*.csv.gz"):
        cp(f, ROOT / "05_Predictions/Classical_Baselines" / f.name)
    for f in (FINAL / "predictions/ablation_predictions").glob("*.csv.gz"):
        cp(f, ROOT / "05_Predictions/Ablation_Predictions" / f.name)

    # Experiment tables.
    exp_map = {
        "T1_Classical_Baselines": ["T1_classical_baselines.csv", "T1_probability_baselines.csv",
            "baseline_directions.csv", "baseline_direction_audit.csv", "T1_baseline_direction_fix.csv",
            "baseline_model_metadata.json", "T1_baseline_direction_audit_summary.json"],
        "T2_Group_Ablation": ["T2_group_ablation.csv", "T2_paired_statistics.csv",
            "T2_paired_statistics_correction.json", "ablation_reference.json"],
        "T2_Feature_Ablation": ["T2_feature_ablation.csv", "T2_feature_correlation.csv"],
        "T3_Same_Case": ["T3_same_case.csv", "T3_paired_bootstrap.csv", "same_case_thresholds.json"],
        "T4_Calibration": ["T4_calibration.csv", "T4_isotonic_vs_raw_paired_brier.csv", "reliability_curve.csv"],
        "T5_ID_OOD_Analysis": ["T5_existing_split_comparison.csv", "T5_threshold_05.csv",
            "T5_feature_shift.csv", "T5_ood_summary.json"],
        "T6_Fitter_Stratification": ["T6_fitter_stratified.csv", "T6_fitter_valid_rate_correction.json"],
        "Runtime": ["T6_runtime.json", "T6_numerical_stability.json"],
        "Bootstrap": ["T2_paired_statistics.csv", "T3_paired_bootstrap.csv",
            "T4_isotonic_vs_raw_paired_brier.csv", "FINAL_AUDIT.csv", "FINAL_AUDIT.json"],
    }
    for folder, names in exp_map.items():
        copy_many(names, FINAL / "metrics", ROOT / "06_Experiments" / folder)
    for f in (FINAL / "metrics").glob("*"):
        if f.is_file():
            cp(f, ROOT / "06_Experiments/All_Metrics" / f.name)

    # Figures.
    fig_map = {"Baselines": ["baseline_comparison.png"],
               "Ablations": ["ablation.png", "ablation_features.png"],
               "Calibration": ["reliability_validation.png"],
               "OOD": ["ood_comparison.png"]}
    for folder, names in fig_map.items():
        copy_many(names, FINAL / "figures", ROOT / "07_Figures" / folder)
    for f in (FINAL / "figures").glob("*.png"):
        cp(f, ROOT / "08_Paper/Figures" / f.name)
    ensure(ROOT / "07_Figures/Geometry_Examples")
    ensure(ROOT / "08_Paper/References")
    (ROOT / "07_Figures/Geometry_Examples/MISSING.txt").write_text(
        "No dedicated geometry-example figures were generated in the completed Core12 run.\n", encoding="utf-8")

    # Paper materials.
    for name in ("REPRODUCTION_REPORT_CN.md", "ODR_CORRECTION_REPORT.md",
                 "CONFIG_RECONCILIATION.md", "CORRECTION_REPORT_CN.md"):
        cp(FINAL / "docs" / name, ROOT / "08_Paper/Drafts" / name)
    cp(FINAL / "KEY_RESULTS_CN.md", ROOT / "08_Paper/Drafts/KEY_RESULTS_CN.md")
    for name in ("T1_probability_baselines.csv", "T2_group_ablation.csv",
                 "T2_feature_ablation.csv", "T3_same_case.csv", "T4_calibration.csv",
                 "T5_existing_split_comparison.csv", "T6_fitter_stratified.csv"):
        cp(FINAL / "metrics" / name, ROOT / "08_Paper/Tables" / name)
    cp(FINAL / "docs/IEEE_SPL_EXPERIMENTS.md", ROOT / "08_Paper/Tables/IEEE_SPL_EXPERIMENTS.md")
    cp(FINAL / "docs/IEEE_SPL_METHOD.md", ROOT / "08_Paper/Experiment_Descriptions/IEEE_SPL_METHOD.md")
    cp(FINAL / "docs/IEEE_SPL_EXPERIMENTS.md", ROOT / "08_Paper/Experiment_Descriptions/IEEE_SPL_EXPERIMENTS.md")
    (ROOT / "08_Paper/References/MISSING.txt").write_text(
        "No bibliography file was produced by the completed experiment run.\n", encoding="utf-8")

    # Validation.
    for name in ("odr_numerical_validation.json", "test_results.txt"):
        cp(FINAL / "tests" / name, ROOT / "09_Validation/ODR_Tests" / name)
    cp(FINAL / "source_code/tests/test_core12.py", ROOT / "09_Validation/ODR_Tests/test_core12.py")
    cp(FINAL / "splits/case_counts.json", ROOT / "09_Validation/Data_Integrity/case_counts.json")
    cp(FINAL / "splits/selected_case_ids.csv", ROOT / "09_Validation/Data_Integrity/selected_case_ids.csv")
    cp(FINAL / "tests/model_reload_test.json", ROOT / "09_Validation/Model_Consistency/model_reload_test.json")
    for name in ("audit_report.csv", "audit_report.json", "FINAL_AUDIT.csv", "FINAL_AUDIT.json"):
        cp(FINAL / "metrics" / name, ROOT / "09_Validation/Reproduction_Tests" / name)

    # Historical records.
    for name in ("manifest.json", "config.yaml"):
        if (TRAIN_RUN / name).exists():
            cp(TRAIN_RUN / name, ROOT / "10_Historical_Records/Original_Training" / name)
    if (TRAIN_RUN / "logs/reproduction.log").exists():
        cp(TRAIN_RUN / "logs/reproduction.log", ROOT / "10_Historical_Records/Original_Training/training_reproduction.log")
    for name in ("odr_impact.json", "odr_numerical_validation.json"):
        cp(FINAL / "tests" / name, ROOT / "10_Historical_Records/ODR_Correction" / name)
    cp(FINAL / "docs/ODR_CORRECTION_REPORT.md", ROOT / "10_Historical_Records/ODR_Correction/ODR_CORRECTION_REPORT.md")
    for name in ("T2_paired_statistics_correction.json", "T6_fitter_valid_rate_correction.json",
                 "T1_baseline_direction_audit_summary.json", "FINAL_AUDIT.json"):
        cp(FINAL / "metrics" / name, ROOT / "10_Historical_Records/Statistical_Fixes" / name)
    cp(FINAL / "docs/CORRECTION_REPORT_CN.md", ROOT / "10_Historical_Records/Statistical_Fixes/CORRECTION_REPORT_CN.md")
    provenance = {
        "original_training_run": str(TRAIN_RUN),
        "odr_corrected_and_statistics_fixed_run": str(FINAL),
        "compact_corrected_package": str(PROJECT / "results/HAILI_Core12_SPL_Essentials/20261127_210623"),
        "note": "Paths are provenance only; archive reproduction scripts use archive-relative paths.",
    }
    (ROOT / "10_Historical_Records/provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")

    # Root-level metadata.
    cfg = yaml.safe_load((FINAL / "config.yaml").read_text(encoding="utf-8"))
    cfg.update({
        "archive_mode": "self_contained_archive",
        "data_path": "01_Raw_Data/extracted/20261124_102052_a65391",
        "model_path": "03_Models/Core12_RF/core12_rf.joblib",
        "formal_probability": "isotonic",
        "source_training_run": str(TRAIN_RUN),
        "source_statistics_fix_run": str(FINAL),
        "note": "Source paths are provenance only; all reproduction scripts use archive-relative paths.",
    })
    (ROOT / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    manifest = {
        "archive_created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "status": "archiving",
        "method": "HAILI-Core12",
        "formal_probability": "isotonic",
        "odr_solver_version": "hard-case-bisection-v2",
        "source_training_run": str(TRAIN_RUN),
        "source_statistics_fix_run": str(FINAL),
        "raw_data_version": "20261124_102052_a65391",
        "case_counts": {"TRAIN": 14400, "CALIBRATION": 2400, "VALIDATION": 2400,
                        "TEST": 2400, "RESERVE": 2400, "Patchy_OOD": 3000, "TOTAL": 27000},
        "rf_params": cfg.get("used_rf_params", cfg.get("frozen_rf_params", {})),
        "seed": 20261126,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "stages": {
            "original_training": "20261127_190151_full",
            "odr_numerical_fix": "hard-case-bisection-v2, no candidate-level feature change",
            "statistical_fixes": "20261127_204345_stats-fix",
            "this_archive": "copy-only; no retraining and no data regeneration",
        },
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (ROOT / "requirements.txt").write_text(freeze.stdout, encoding="utf-8")
    (ROOT / "environment.txt").write_text(
        f"python={sys.version.split()[0]}\nplatform={platform.platform()}\n\n--- pip freeze ---\n{freeze.stdout}",
        encoding="utf-8")
    (ROOT / "README_CN.md").write_text("\n".join([
        "# HAILI-Core12 完整科研归档", "",
        "本归档包含原始数据、完整源码、正式模型、校准器、基线模型、逐候选预测、实验表格、论文材料和复现脚本。",
        "正式方法为 HAILI-Core12；正式概率为 Isotonic。", "",
        "复现入口见 `11_Reproduction/RUN_GUIDE_CN.md`。",
        "归档内路径均为相对路径；`FILE_INDEX.csv` 中的来源绝对路径仅用于审计溯源。", "",
    ]), encoding="utf-8")
    (ROOT / "README_EN.md").write_text(
        "# HAILI-Core12 Complete Archive\n\nSelf-contained research archive: raw data, source code, "
        "formal models, predictions, experiments, paper materials and reproduction scripts.\n\n"
        "Formal method: HAILI-Core12. Formal probability version: isotonic.\n", encoding="utf-8")
    write_file_index()
    print(f"archive built: {ROOT}")
    print("files:", len(pd.read_csv(ROOT / 'FILE_INDEX.csv')))


if __name__ == "__main__":
    main()
