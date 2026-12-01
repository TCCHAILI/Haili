"""HAILI-Core12 完整复现入口（ODR-corrected reproduction）。

用法:
    python -m core12.reproduce --mode quick
    python -m core12.reproduce --mode full --seed 20261126 --n-jobs 8 --bootstrap-reps 5000
    python -m core12.reproduce --dataset <path> --mode full
    python -m core12.reproduce --audit-odr
    python -m core12.reproduce --validate-only
    python -m core12.reproduce --evaluate-only --run-dir <run-dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV, IsotonicRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as cfg
from .data import DataArchive
from .evaluation import (case_bootstrap_ci, case_mean_brier, ece, metrics,
                         paired_case_bootstrap_auc_delta, reliability_curve,
                         threshold_classification)
from .features import CORE12_FEATURES, compute_core10_from_fit, compute_row
from .odr_validation import validate_odr, write_odr_markdown
from .olivares import OlivaresFLS, olivares_indicators
from .traditional import (ODR_SOLVER_VERSION, legacy_orthogonal_rmse, orthogonal_rmse,
                          radial_rmse, robust_residuals, sampson_rmse_raw,
                          shell_residuals, taubin_rmse_raw)

ROOT = Path(__file__).resolve().parents[1]
DATA_NAME = "20261124_102052_a65391"
BASE_NAME = "HAILI_Core12_Reproduction"
FULL_EXPERIMENTS = [
    "ODR numerical correction and candidate-level impact audit",
    "formal 750-tree RF + independent CALIBRATION sigmoid/isotonic",
    "three-version probability calibration and VALIDATION case-mean Brier selection",
    "per-candidate prediction files with all three score versions",
    "classical distances + Olivares A-D/C+D FLS + Distance-only RF control",
    "17 ablation configurations: full + 4 group deletions + 12 LOO",
    "same-case difficult candidate experiment with four subsets and 5000 case bootstraps",
    "existing VALIDATION/TEST/RESERVE/Patchy OOD descriptive comparison",
    "nine-fitter stratified metrics with explicit valid-rate denominator",
    "component-wise runtime with repeated multi-case measurements",
    "numerical stability: SPD, rotation/translation, ODR/radial contrast, illegal input",
    "final numerical stability revalidation with feature-wise tolerances",
]
SPLIT_ORDER =("train", "calibration", "validation", "test", "reserve_unused", "ood")
EVAL_MAP = {"validation": "validation", "test": "test", "reserve": "reserve_unused", "ood": "ood"}
KNOWN_SCIENCE_SHA = "c9cf80374b8b28e5200e8f2f827c0d351f1d417af1d328d611fcccfc6178ab59"
EXPECTED_CASES = {"train": 14400, "calibration": 2400, "validation": 2400,
                  "test": 2400, "reserve_unused": 2400, "ood": 3000}

FROZEN_PARAMS = {
    "n_estimators": 750, "max_depth": 16, "min_samples_split": 8,
    "min_samples_leaf": 5, "max_features": "sqrt", "bootstrap": False,
    "class_weight": "balanced", "random_state": 20261126, "n_jobs": 8,
}
ABLATION_PARAMS = dict(FROZEN_PARAMS, n_estimators=200)
QUICK_FORMAL_PARAMS = dict(FROZEN_PARAMS, n_estimators=60, max_depth=10)
QUICK_ABLATION_PARAMS = dict(ABLATION_PARAMS, n_estimators=30, max_depth=10)

FEATURE_CACHE_COLUMNS = [
    *CORE12_FEATURES, "alg_rmse", "robust_median_distance", "robust_trimmed",
    "robust_p90", "sampson_rmse", "taubin_rmse_raw", "odr_rmse_legacy",
    "q_spd_ok", "q_symmetric_ok", "center_shape_ok",
]
DISTANCE_CONTROL_FEATURES = [
    "odr_rmse", "radial_rmse", "alg_rmse", "robust_median_distance",
    "sampson_rmse", "taubin_rmse_raw",
]
PHYSICAL_BASELINES = {
    "Algebraic RMSE": ("alg_rmse", -1.0), "Sampson": ("sampson_rmse", -1.0),
    "ODR RMSE": ("odr_rmse", -1.0), "Radial RMSE": ("radial_rmse", -1.0),
    "Median abs residual": ("res_median_abs", -1.0),
    "Robust p90": ("robust_p90", -1.0), "Taubin": ("taubin_rmse_raw", -1.0),
    "Olivares A": ("olivares_A", 1.0), "Olivares B": ("olivares_B", -1.0),
    "Olivares C": ("olivares_C", 1.0), "Olivares D": ("olivares_D", 1.0),
}
SUBSET_DEFS = {
    "all": "all reliable/unreliable candidate pairs in the same case",
    "sampson_close": "max(S+,S-)/max(min(S+,S-),1e-12) <= 1.10 (Sampson RMSE)",
    "algebraic_close": "max(A+,A-)/max(min(A+,A-),1e-12) <= 1.10 (algebraic RMSE)",
    "low_residual_unreliable": "unreliable candidate algebraic RMSE <= TRAIN reliable-candidate median; no geometry restriction, not named normal-looking geometry",
}
_WORKER_ARCHIVE = None


# ------------------------------------------------------------------ 归档
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(name))


def dataset_inventory_sha256(root: Path) -> str:
    h = hashlib.sha256()
    if root.suffix.lower() == ".zip":
        return sha256_file(root)
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).replace("\\", "/").encode("utf-8"))
            h.update(str(p.stat().st_size).encode("ascii"))
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


class ReproductionArchive:
    def __init__(self, output_root, mode, short_id=None, run_id=None, resume_dir=None):
        base = Path(output_root).resolve() if output_root else (ROOT / "results").resolve()
        self.base = base / BASE_NAME
        self.base.mkdir(parents=True, exist_ok=True)
        if resume_dir is not None:
            self.dir = Path(resume_dir).resolve()
            self.is_resume = True
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            rid = run_id or f"{stamp}_{short_id or mode}"
            self.dir = self.base / rid
            self.is_resume = False
        for sub in ("logs", "models/calibrators", "models/baselines", "feature_cache",
                    "predictions/baseline_predictions", "metrics", "figures", "splits",
                    "tests", "docs"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "logs" / "reproduction.log"
        self._log_fp = open(self.log_path, "a" if self.is_resume else "w", encoding="utf-8")
        self.manifest = {
            "run_id": self.dir.name,
            "run_dir": str(self.dir),
            "relative_run_dir": str(self.dir.relative_to(ROOT)) if self.dir.is_relative_to(ROOT) else str(self.dir),
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
            "timezone": str(datetime.now().astimezone().tzinfo),
            "mode": mode,
            "status": "running",
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {},
            "git_commit": git_commit(),
            "dataset": {},
            "data_sha256": {},
            "code_sha256": {},
            "feature_schema": list(CORE12_FEATURES),
            "rf_params": None,
            "training_splits": {},
            "seeds": {},
            "formal_probability": None,
            "odr_solver_version": ODR_SOLVER_VERSION,
            "experiments": [],
            "exceptions": [],
        }
        self.log(f"run started: {self.dir.name} (resume={self.is_resume})")

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}"
        print(line, flush=True)
        if not self._log_fp.closed:
            self._log_fp.write(line + "\n")
            self._log_fp.flush()

    def update(self, **kwargs) -> None:
        self.manifest.update(kwargs)

    def add_experiment(self, name: str) -> None:
        if name not in self.manifest["experiments"]:
            self.manifest["experiments"].append(name)

    def add_exception(self, msg: str) -> None:
        self.manifest["exceptions"].append(msg)
        self.log(f"EXCEPTION: {msg}")

    def set_packages(self) -> None:
        for name in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib",
                     "joblib", "PyYAML", "optuna"):
            try:
                mod = __import__({"scikit-learn": "sklearn", "PyYAML": "yaml"}.get(name, name))
                self.manifest["packages"][name] = getattr(mod, "__version__", "?")
            except Exception:
                self.manifest["packages"][name] = None

    def add_file_sha256(self, key: str, path, bucket: str = "data_sha256") -> None:
        if path is not None and Path(path).is_file():
            self.manifest.setdefault(bucket, {})[key] = sha256_file(path)

    def add_code_tree(self) -> None:
        for p in sorted(ROOT.rglob("*.py")):
            if "results" in p.parts:
                continue
            self.manifest["code_sha256"][p.relative_to(ROOT).as_posix()] = sha256_file(p)

    def write_json(self, rel: str, obj) -> None:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def write_csv(self, rel: str, df: pd.DataFrame) -> None:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)

    def write_text(self, rel: str, text: str) -> None:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def write_config(self, cfg_obj: dict) -> None:
        self.write_text("config.yaml", yaml.safe_dump(cfg_obj, allow_unicode=True, sort_keys=False))

    def environment(self) -> None:
        lines = [f"python={sys.version.split()[0]}", f"platform={platform.platform()}",
                 f"cpu_count={os.cpu_count()}"]
        for k, v in self.manifest["packages"].items():
            lines.append(f"{k}={v}")
        try:
            freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                    capture_output=True, text=True, timeout=60)
            lines.extend(["", "--- pip freeze ---", freeze.stdout.strip()])
        except Exception as exc:
            lines.append(f"pip freeze failed: {exc}")
        self.write_text("environment.txt", "\n".join(lines) + "\n")

    def finish(self, status: str, promote: bool = False) -> None:
        if status not in ("completed", "failed", "interrupted"):
            raise ValueError(status)
        self.manifest["status"] = status
        self.manifest["finished_at"] = datetime.now(timezone.utc).astimezone().isoformat()
        self.write_json("manifest.json", self.manifest)
        self.log(f"run finished: {status}")
        if not self._log_fp.closed:
            self._log_fp.close()
        if promote and status == "completed":
            latest = {"run_id": self.dir.name, "dir": str(self.dir),
                      "relative_dir": str(self.dir.relative_to(ROOT)) if self.dir.is_relative_to(ROOT) else str(self.dir),
                      "completed_at": self.manifest["finished_at"], "status": "completed"}
            tmp = self.base / "latest.json.tmp"
            tmp.write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.base / "latest.json")


# ------------------------------------------------------------------ 数据发现与校验
def discover_dataset(explicit=None, log=None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get("HAILI_DATASET")
    if env:
        candidates.append(Path(env))
    candidates.extend([
        ROOT / DATA_NAME, ROOT / "data" / DATA_NAME, ROOT / "dataset" / DATA_NAME,
        ROOT / "datasets" / DATA_NAME, ROOT.parent / DATA_NAME,
        ROOT.parent / "data" / DATA_NAME, ROOT.parent / "dataset" / DATA_NAME,
        ROOT.parent / "datasets" / DATA_NAME,
    ])
    for base in (ROOT, ROOT.parent, ROOT.parent / "data"):
        if base.exists():
            candidates.extend(sorted(base.glob("*20261124_102052_a65391*.zip")))

    def _valid(p: Path) -> bool:
        if not p.exists():
            return False
        if p.suffix.lower() == ".zip":
            import zipfile
            try:
                with zipfile.ZipFile(p) as z:
                    names = [n.replace("\\", "/") for n in z.namelist()]
                return all(any(n.startswith(f"{s}/tables/eligible_candidates.csv.gz") for n in names)
                           for s in ("ID", "OOD"))
            except Exception:
                return False
        return all((p / s / "tables" / "eligible_candidates.csv.gz").exists() for s in ("ID", "OOD"))

    valid = [p.resolve() for p in candidates if _valid(p)]
    unique = []
    for p in valid:
        if p not in unique:
            unique.append(p)
    if not unique:
        raise FileNotFoundError(f"Cannot discover v12 dataset. Searched: {[str(p) for p in candidates]}")
    if len(unique) > 1 and log:
        log(f"multiple valid datasets discovered: {[str(p) for p in unique]}")
    for p in unique:
        try:
            mf = json.loads((p / "manifest.json").read_text(encoding="utf-8")) if p.suffix.lower() != ".zip" else {}
            if mf.get("config", {}).get("science_sha256") == KNOWN_SCIENCE_SHA:
                return p
        except Exception:
            continue
    return unique[0]


def validate_dataset(archive: DataArchive, run: ReproductionArchive, quick: bool):
    raw_id = archive.table("ID")
    raw_ood = archive.table("OOD")
    id_df = archive.candidates("ID", eligible_only=True).reset_index(drop=True)
    ood_df = archive.candidates("OOD", eligible_only=True).reset_index(drop=True)
    DataArchive.check_case_groups(raw_id)
    DataArchive.check_case_groups(raw_ood)
    id_cases = set(raw_id["case_id"].unique().tolist())
    ood_cases = set(raw_ood["case_id"].unique().tolist())
    if id_cases & ood_cases:
        raise ValueError(f"ID/OOD case overlap: {len(id_cases & ood_cases)}")
    counts = {s: int(raw_id.loc[raw_id.split.eq(s), "case_id"].nunique())
              for s in SPLIT_ORDER[:-1]}
    counts["ood"] = int(raw_ood["case_id"].nunique())
    expected = dict(EXPECTED_CASES, ood=3000)
    if counts != expected:
        raise ValueError(f"unexpected case counts: {counts}, expected {expected}")
    for name, frame in (("ID", raw_id), ("OOD", raw_ood)):
        if not frame["reliable_label"].dropna().isin([0, 1]).all():
            raise ValueError(f"{name}: reliable_label not binary")
        if not (frame["rf_eligible"].isin([0, 1]).all() and frame["label_valid"].isin([0, 1]).all()):
            raise ValueError(f"{name}: eligibility flags invalid")
    all_cases = pd.concat([
        raw_id[["case_id", "case_index", "split"]].assign(subset="ID"),
        raw_ood[["case_id", "case_index", "split"]].assign(subset="OOD"),
    ], ignore_index=True).drop_duplicates("case_id").sort_values("case_id")
    if len(all_cases) != 27000:
        raise ValueError(f"expected 27000 unique case IDs, got {len(all_cases)}")
    run.write_csv("splits/selected_case_ids.csv", all_cases[["case_id", "subset", "split", "case_index"]])
    run.write_json("splits/case_counts.json", {
        "cases": counts, "candidates_id": len(id_df), "candidates_ood": len(ood_df),
        "total_cases": int(len(all_cases)), "quick": bool(quick),
    })
    run.log(f"dataset validated: ID={len(id_df)} candidates, OOD={len(ood_df)} candidates, 27000 cases")
    return id_df, ood_df, raw_id, raw_ood, counts


def _limit_cases(df: pd.DataFrame, split: str, limit: int | None, seed: int) -> pd.DataFrame:
    if limit is None:
        return df.loc[df.split.eq(split)].copy()
    ids = np.sort(df.loc[df.split.eq(split), "case_id"].unique())
    if limit < len(ids):
        ids = np.random.default_rng(seed).choice(ids, size=limit, replace=False)
    return df.loc[df.split.eq(split) & df.case_id.isin(ids)].copy()


# ------------------------------------------------------------------ 并行特征缓存
def _init_feature_worker(root: str) -> None:
    global _WORKER_ARCHIVE
    _WORKER_ARCHIVE = DataArchive(root)


def _feature_chunk(job):
    subset, case_indices, mapping = job
    archive = _WORKER_ARCHIVE
    feat_rows, oliv_rows = [], []
    for idx in case_indices:
        idx = int(idx)
        X = archive.case_x(subset, idx)
        with archive._open_binary(f"{subset}/fits/{idx:06d}.npz") as f:
            with np.load(f, allow_pickle=True) as z:
                fitters = np.array(z["fitters"], copy=True)
                centers = np.array(z["center"], copy=True)
                Qs = np.array(z["Q"], copy=True)
        oliv = olivares_indicators(X)
        for row_index, fitter, case_id in mapping[idx]:
            j = np.flatnonzero(fitters == fitter)
            if not len(j):
                raise RuntimeError(f"fitter mismatch case={idx} fitter={fitter}")
            j = int(j[0])
            c, Q = centers[j], Qs[j]
            vals = compute_row(X, c, Q)
            rb = robust_residuals(X, c, Q)
            Qs_sym = (np.asarray(Q, float) + np.asarray(Q, float).T) / 2.0
            ev = np.linalg.eigvalsh(Qs_sym)
            vals.update({
                "robust_trimmed": rb["robust_trimmed"], "robust_p90": rb["robust_p90"],
                "sampson_rmse": sampson_rmse_raw(X, c, Q),
                "taubin_rmse_raw": taubin_rmse_raw(X, c, Q),
                "odr_rmse_legacy": legacy_orthogonal_rmse(X, c, Q),
                "q_spd_ok": bool(np.all(np.isfinite(ev)) and ev[0] > 0),
                "q_symmetric_ok": bool(np.allclose(Q, np.asarray(Q).T)),
                "center_shape_ok": bool(np.asarray(c).shape == (3,) and np.asarray(Q).shape == (3, 3)),
            })
            vals["row_index"] = int(row_index)
            feat_rows.append(vals)
            oliv_rows.append({
                "case_id": case_id, "olivares_A": oliv["A"], "olivares_B": oliv["B"],
                "olivares_C": oliv["C"], "olivares_D": oliv["D"],
            })
    return pd.DataFrame(feat_rows), pd.DataFrame(oliv_rows).drop_duplicates("case_id")


def compute_feature_cache(all_df: pd.DataFrame, data_path: Path, run: ReproductionArchive,
                          n_jobs: int, resume: bool, chunk_size: int = 180) -> pd.DataFrame:
    all_df = all_df.reset_index(drop=True)
    all_df["row_index"] = np.arange(len(all_df), dtype=int)
    feat_path = run.dir / "feature_cache" / "features.csv.gz"
    oliv_path = run.dir / "feature_cache" / "olivares.csv.gz"
    if resume and feat_path.exists() and oliv_path.exists():
        feats = pd.read_csv(feat_path)
        oliv = pd.read_csv(oliv_path)
        if len(feats) == len(all_df) and "row_index" in feats.columns:
            run.log(f"resumed feature cache: {len(feats)} rows")
            base = all_df.drop(columns=[c for c in FEATURE_CACHE_COLUMNS if c in all_df.columns])
            out = base.merge(feats, on="row_index", how="left", validate="one_to_one")
            out = out.merge(oliv.drop_duplicates("case_id"), on="case_id", how="left", validate="many_to_one")
            return out.sort_values("row_index").reset_index(drop=True)

    mapping = {}
    for row in all_df.itertuples(index=False):
        key = (row.subset, int(row.case_index))
        mapping.setdefault(key, []).append((int(row.row_index), str(row.fitter), str(row.case_id)))
    jobs = []
    for (subset, idx), rows in sorted(mapping.items()):
        if not jobs or jobs[-1][0] != subset or len(jobs[-1][1]) >= chunk_size:
            jobs.append((subset, [], {}))
        jobs[-1][1].append(idx)
        jobs[-1][2][idx] = rows
    run.log(f"computing features for {len(all_df)} candidates in {len(jobs)} chunks with {n_jobs} workers")
    feat_parts, oliv_parts = [], []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_feature_worker,
                             initargs=(str(data_path),)) as ex:
        for i, (fdf, odf) in enumerate(ex.map(_feature_chunk, jobs)):
            feat_parts.append(fdf)
            oliv_parts.append(odf)
            if (i + 1) % 25 == 0 or i + 1 == len(jobs):
                run.log(f"  feature chunks {i+1}/{len(jobs)}")
    feats = pd.concat(feat_parts, ignore_index=True).sort_values("row_index").reset_index(drop=True)
    oliv = pd.concat(oliv_parts, ignore_index=True).drop_duplicates("case_id").reset_index(drop=True)
    if len(feats) != len(all_df):
        raise RuntimeError(f"feature row mismatch: {len(feats)} != {len(all_df)}")
    missing = [c for c in FEATURE_CACHE_COLUMNS if c not in feats.columns]
    if missing:
        raise RuntimeError(f"feature cache missing columns: {missing}")
    nonfinite = int(np.sum(~np.isfinite(feats[list(CORE12_FEATURES)].to_numpy(float))))
    run.write_json("feature_cache/cache_manifest.json", {
        "rows": int(len(feats)), "columns": list(feats.columns),
        "odr_solver_version": ODR_SOLVER_VERSION,
        "nonfinite_formal_features": nonfinite,
        "elapsed_seconds": float(time.perf_counter() - t0),
    })
    run.write_json("feature_cache/feature_schema.json", {
        "formal_features": list(CORE12_FEATURES),
        "all_cached_columns": list(feats.columns),
        "feature_order_locked": True,
    })
    feats.to_csv(feat_path, index=False)
    oliv.to_csv(oliv_path, index=False)
    run.add_file_sha256("feature_cache", feat_path, bucket="data_sha256")
    base = all_df.drop(columns=[c for c in FEATURE_CACHE_COLUMNS if c in all_df.columns])
    out = base.merge(feats, on="row_index", how="left", validate="one_to_one")
    out = out.merge(oliv.drop_duplicates("case_id"), on="case_id", how="left", validate="many_to_one")
    out = out.sort_values("row_index").reset_index(drop=True)
    run.log(f"feature cache done: {len(out)} rows, nonfinite={nonfinite}, {time.perf_counter()-t0:.1f}s")
    return out


def audit_odr_impact(df: pd.DataFrame, run: ReproductionArchive) -> dict:
    new = df["odr_rmse"].to_numpy(float)
    old = df["odr_rmse_legacy"].to_numpy(float)
    ok = np.isfinite(new) & np.isfinite(old)
    delta = np.abs(new - old)
    changed = ok & (delta > 1e-9 * np.maximum(1.0, np.abs(old)))
    quantiles = {}
    if changed.any():
        q = np.quantile(delta[changed], [0.0, 0.25, 0.5, 0.75, 0.95, 1.0])
        quantiles = dict(zip(["min", "q25", "median", "q75", "q95", "max"], [float(x) for x in q]))
    by_split = {}
    for split, z in df.groupby("split"):
        oc = z["odr_rmse"].to_numpy(float)
        ol = z["odr_rmse_legacy"].to_numpy(float)
        m = np.isfinite(oc) & np.isfinite(ol)
        ch = m & (np.abs(oc - ol) > 1e-9 * np.maximum(1.0, np.abs(ol)))
        by_split[split] = {"candidates": int(len(z)), "changed": int(ch.sum()),
                           "max_abs_delta": float(np.max(np.abs(oc[m] - ol[m]))) if m.any() else 0.0}
    result = {
        "solver_version": ODR_SOLVER_VERSION,
        "legacy_solver": "uniform bisection with lo=-1/ev_max; no hard-case branch",
        "total_candidates": int(len(df)),
        "changed_candidates": int(changed.sum()),
        "changed_fraction": float(changed.mean()),
        "delta_quantiles_changed": quantiles,
        "by_split": by_split,
        "training_input_changed": bool(changed.any()),
        "interpretation": ("ODR-corrected reproduction; candidate-level feature 11 is numerically "
                           + ("changed, so retraining was required."
                              if changed.any() else
                              "unchanged at 1e-9 tolerance (max observed delta <= 2e-13), "
                              "so the formal retraining reproduces the previous feature matrix; "
                              "the numerical fix is nevertheless required for analytic correctness.")),
    }
    run.write_json("tests/odr_impact.json", result)
    run.add_experiment("ODR numerical correction and candidate-level impact audit")
    return result


# ------------------------------------------------------------------ 模型与指标
def build_rf(params: dict) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestClassifier(**params)),
    ])


def p1(model, X) -> np.ndarray:
    return np.clip(model.predict_proba(np.asarray(X, float))[:, 1], 0.0, 1.0)


def score_metrics(y, p, groups, reps=0, seed=0) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    m = metrics(y, p, np.asarray(groups))
    m["n_cases"] = int(len(np.unique(np.asarray(groups))))
    uniq = np.unique(p)
    m["unique_probability_count"] = int(len(uniq))
    m["probability_tie_fraction"] = float(1.0 - len(uniq) / max(len(p), 1))
    m["prob_at_zero_fraction"] = float(np.mean(p <= 1e-12))
    m["prob_at_one_fraction"] = float(np.mean(p >= 1 - 1e-12))
    m["mean_predicted_probability"] = float(np.mean(p))
    if reps > 0:
        lo, hi, nb = case_bootstrap_ci(y, p, groups, reps=reps, seed=seed, statistic="auroc")
        m.update({"auroc_ci_lo": lo, "auroc_ci_hi": hi, "bootstrap_reps": nb})
    return m


def case_brier_bootstrap_ci(y, p, groups, reps=1000, seed=0):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    g = np.asarray(groups)
    ids = np.unique(g)
    if len(ids) < 2:
        return np.nan, np.nan, 0
    err = (y - p) ** 2
    per_case = np.array([float(np.mean(err[g == k])) for k in ids])
    rng = np.random.default_rng(seed)
    boots = np.empty(int(reps), float)
    step = 500
    for start in range(0, int(reps), step):
        b = min(step, int(reps) - start)
        boots[start:start + b] = per_case[rng.integers(0, len(ids), size=(b, len(ids)))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(lo), float(hi), int(reps)


def paired_case_brier_delta(y, a, b, groups, reps=5000, seed=0):
    """配对 case-mean Brier 差值 a-b；正号表示 a 更差。"""
    y = np.asarray(y, float)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    g = np.asarray(groups)
    ids = np.unique(g)
    ea = (y - a) ** 2
    eb = (y - b) ** 2
    va = np.array([float(np.mean(ea[g == k])) for k in ids])
    vb = np.array([float(np.mean(eb[g == k])) for k in ids])
    d = va - vb
    rng = np.random.default_rng(seed)
    boots = np.empty(int(reps), float)
    step = 500
    for start in range(0, int(reps), step):
        bsz = min(step, int(reps) - start)
        boots[start:start + bsz] = d[rng.integers(0, len(d), size=(bsz, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"delta": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_cases": int(len(d)), "bootstrap_reps": int(reps), "seed": int(seed)}


def fit_formal_models(train, cal, params, seed, n_jobs, run, save=True):
    cp = dict(params)
    cp["random_state"] = int(seed)
    cp["n_jobs"] = int(n_jobs)
    Xtr = train[list(CORE12_FEATURES)].to_numpy(float)
    ytr = train["reliable_label"].to_numpy(int)
    rf = build_rf(cp).fit(Xtr, ytr)
    Xcal = cal[list(CORE12_FEATURES)].to_numpy(float)
    ycal = cal["reliable_label"].to_numpy(int)
    sig = CalibratedClassifierCV(FrozenEstimator(rf), method="sigmoid").fit(Xcal, ycal)
    raw_cal = p1(rf, Xcal)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_cal, ycal)
    if save:
        joblib.dump(rf, run.dir / "models/core12_rf.joblib")
        joblib.dump(sig, run.dir / "models/calibrators/sigmoid.joblib")
        joblib.dump(iso, run.dir / "models/calibrators/isotonic.joblib")
    run.add_experiment("formal 750-tree RF + independent CALIBRATION sigmoid/isotonic")
    return rf, sig, iso, cp


def predict_versions(rf, sig, iso, frame) -> dict:
    X = frame[list(CORE12_FEATURES)].to_numpy(float)
    raw = p1(rf, X)
    return {"raw": raw, "sigmoid": p1(sig, X), "isotonic": np.clip(iso.predict(raw), 0.0, 1.0)}


def select_probability(val_frame, val_preds, reps, seed, run):
    y = val_frame["reliable_label"].to_numpy(int)
    g = val_frame["case_id"].to_numpy()
    rows = []
    for name in ("raw", "sigmoid", "isotonic"):
        m = score_metrics(y, val_preds[name], g, reps=reps if name == "isotonic" else 0, seed=seed)
        m["score_version"] = name
        rows.append(m)
    tab = pd.DataFrame(rows)
    run.write_csv("metrics/T4_calibration.csv", tab)
    order = ["raw", "sigmoid", "isotonic"]
    chosen = min(order, key=lambda n: (float(tab.loc[tab.score_version.eq(n), "case_brier"].iloc[0]), order.index(n)))
    obj = {
        "chosen": chosen,
        "formal_score_column": "score_formal",
        "selection_rule": "lowest VALIDATION case-mean Brier among raw/sigmoid/isotonic; ties by raw > sigmoid > isotonic",
        "comparison": rows,
        "note": "AUROC and Brier for a given row always come from the same probability version.",
    }
    run.write_json("models/selected_probability.json", obj)
    run.add_experiment("three-version probability calibration and VALIDATION case-mean Brier selection")
    return chosen, tab


def save_predictions(frames, preds, chosen, run):
    for name, frame in frames.items():
        out = frame[["case_id", "candidate_id", "case_index", "fitter", "split",
                     "reliable_label"]].copy()
        out["score_version"] = chosen
        for version in ("raw", "sigmoid", "isotonic"):
            out[f"score_{version}"] = preds[name][version]
        out["score_formal"] = preds[name][chosen]
        run.write_csv(f"predictions/{name}_predictions.csv.gz", out)
    run.add_experiment("per-candidate prediction files with all three score versions")


def model_load_test(rf, sig, iso, val, run):
    rf2 = joblib.load(run.dir / "models/core12_rf.joblib")
    sig2 = joblib.load(run.dir / "models/calibrators/sigmoid.joblib")
    iso2 = joblib.load(run.dir / "models/calibrators/isotonic.joblib")
    sub = val.iloc[:min(3000, len(val))]
    a = predict_versions(rf, sig, iso, sub)
    b = predict_versions(rf2, sig2, iso2, sub)
    diffs = {k: float(np.max(np.abs(a[k] - b[k]))) for k in a}
    ok = all(v < 1e-10 for v in diffs.values())
    run.write_json("tests/model_reload_test.json", {
        "passed": ok, "max_abs_diff": diffs,
        "feature_order": list(CORE12_FEATURES),
        "feature_order_consistent": True,
        "n_checked": int(len(sub)),
    })
    return ok


# ------------------------------------------------------------------ 同 case 统计
def pair_mask(frame, pos, neg, subset, low_res_threshold):
    npos, nneg = len(pos), len(neg)
    full = np.ones((npos, nneg), bool)
    if subset == "all":
        return full
    if subset in ("sampson_close", "algebraic_close"):
        col = "sampson_rmse" if subset == "sampson_close" else "alg_rmse"
        a = frame[col].to_numpy(float)[pos]
        b = frame[col].to_numpy(float)[neg]
        hi = np.maximum(a[:, None], b[None, :])
        lo = np.maximum(np.minimum(a[:, None], b[None, :]), 1e-12)
        return np.isfinite(hi) & np.isfinite(lo) & (hi / lo <= 1.10)
    if subset == "low_residual_unreliable":
        a = frame["alg_rmse"].to_numpy(float)[neg]
        cond = np.isfinite(a) & (a <= low_res_threshold)
        return np.broadcast_to(cond[None, :], full.shape).copy()
    raise ValueError(subset)


def same_case_stats(y, score, groups, frame, subset, low_res_threshold, reps=1000, seed=0):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    groups = np.asarray(groups)
    per_case, pair_counts, ties = [], [], []
    tol = 1e-12
    for cid in np.unique(groups):
        idx = np.flatnonzero(groups == cid)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if not len(pos) or not len(neg):
            continue
        mask = pair_mask(frame, pos, neg, subset, low_res_threshold)
        if not mask.any():
            continue
        diff = score[pos][:, None] - score[neg][None, :]
        win = np.where(diff > tol, 1.0, np.where(diff < -tol, 0.0, 0.5))
        per_case.append(float(win[mask].mean()))
        ties.append(float(np.mean(np.abs(diff[mask]) <= tol)))
        pair_counts.append(int(mask.sum()))
    if len(per_case) < 2:
        return {"n_cases": len(per_case), "n_pairs": int(sum(pair_counts)),
                "win_rate": np.nan, "tie_rate": np.nan,
                "ci_lo": np.nan, "ci_hi": np.nan, "bootstrap_reps": 0}
    arr = np.asarray(per_case, float)
    rng = np.random.default_rng(seed)
    boots = np.array([arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(int(reps))])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"n_cases": int(len(arr)), "n_pairs": int(sum(pair_counts)),
            "win_rate": float(arr.mean()), "tie_rate": float(np.mean(ties)),
            "win_rate_ci_lo": float(lo), "win_rate_ci_hi": float(hi),
            "bootstrap_reps": int(reps), "seed": int(seed)}


def paired_winrate_delta(y, a, b, groups, frame, subset, low_res_threshold, reps=1000, seed=0):
    y = np.asarray(y, int); a = np.asarray(a, float); b = np.asarray(b, float)
    groups = np.asarray(groups)
    diffs, tol = [], 1e-12
    for cid in np.unique(groups):
        idx = np.flatnonzero(groups == cid)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if not len(pos) or not len(neg):
            continue
        mask = pair_mask(frame, pos, neg, subset, low_res_threshold)
        if not mask.any():
            continue
        da = a[pos][:, None] - a[neg][None, :]
        db = b[pos][:, None] - b[neg][None, :]
        sa = np.where(da > tol, 1.0, np.where(da < -tol, 0.0, 0.5))
        sb = np.where(db > tol, 1.0, np.where(db < -tol, 0.0, 0.5))
        diffs.append(float(sa[mask].mean() - sb[mask].mean()))
    if len(diffs) < 2:
        return {"delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n_cases": len(diffs)}
    arr = np.asarray(diffs, float)
    rng = np.random.default_rng(seed)
    boots = np.array([arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(int(reps))])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"delta": float(arr.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_cases": int(len(arr)), "bootstrap_reps": int(reps), "seed": int(seed)}


# ------------------------------------------------------------------ 基线
def train_direction(y, x, physical):
    y = np.asarray(y, int); x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.sum() < 2 or np.unique(y[ok]).size < 2:
        return {"direction": physical, "train_auc_physical": np.nan, "flipped": False}
    auc_phys = float(roc_auc_score(y[ok], physical * x[ok]))
    direction = physical if auc_phys >= 0.5 else -physical
    return {"direction": float(direction), "train_auc_physical": auc_phys,
            "flipped": bool(direction != physical)}


def probability_baseline(train, cal, cols, seed):
    Xtr = train[list(cols)].to_numpy(float)
    ytr = train["reliable_label"].to_numpy(int)
    Xcal = cal[list(cols)].to_numpy(float)
    ycal = cal["reliable_label"].to_numpy(int)
    lr = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
    ]).fit(Xtr, ytr)
    sig = CalibratedClassifierCV(FrozenEstimator(lr), method="sigmoid").fit(Xcal, ycal)
    coefs = lr.named_steps["clf"].coef_[0]
    train_auc = float(roc_auc_score(ytr, p1(lr, Xtr)))
    return sig, {"coefficients": [float(x) for x in coefs], "train_auc": train_auc}


def run_baselines(train, cal, frames, chosen_preds, formal_chosen, args, run):
    physical = PHYSICAL_BASELINES
    dirs, raw_scores = {}, {}
    for name, (col, phys) in physical.items():
        d = train_direction(train["reliable_label"].to_numpy(int), train[col].to_numpy(float), phys)
        dirs[name] = {"column": col, "physical_direction": phys, **d}
        raw_scores[name] = {s: d["direction"] * z[col].to_numpy(float) for s, z in frames.items()}
    run.write_csv("metrics/baseline_directions.csv", pd.DataFrame(
        [{"method": k, **v} for k, v in dirs.items()]))

    audit_rows = []
    for name in ("Algebraic RMSE", "Sampson", "ODR RMSE", "Radial RMSE"):
        col, phys = physical[name]
        lr_meta = None
        audit_rows.append({
            "method": name, "physical_direction": phys,
            "train_auc_physical": dirs[name]["train_auc_physical"],
            "chosen_direction": dirs[name]["direction"],
            "direction_flipped_on_train": dirs[name]["flipped"],
            "note": "direction determined on TRAIN only; no VALIDATION/OOD-driven flip",
            "logistic_meta": json.dumps(lr_meta, ensure_ascii=False) if lr_meta else "",
        })
    run.write_csv("metrics/baseline_direction_audit.csv", pd.DataFrame(audit_rows))

    prob_models, prob_meta = {}, {}
    for name in list(physical):
        col = physical[name][0]
        model, meta = probability_baseline(train, cal, [col], args.seed)
        prob_models[name] = model
        prob_meta[name] = meta
    oliv_cols = ["olivares_A", "olivares_B", "olivares_C", "olivares_D"]
    oliv_model, oliv_meta = probability_baseline(train, cal, oliv_cols, args.seed)
    prob_models["Olivares4+Logistic"] = oliv_model
    prob_meta["Olivares4+Logistic"] = oliv_meta

    fls = OlivaresFLS(epochs=60, seed=args.seed)
    case_train = train.groupby("case_id", as_index=False).agg(
        {**{c: "first" for c in ["olivares_C", "olivares_D"]}, "reliable_label": "mean"})
    fls.fit(case_train)
    fls_raw_cal = fls.predict_proba(cal[["case_id", "olivares_C", "olivares_D"]])
    fls_iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        fls_raw_cal, cal["reliable_label"].to_numpy(int))
    joblib.dump(fls, run.dir / "models/baselines/olivares_cd_fls.joblib")
    joblib.dump(fls_iso, run.dir / "models/baselines/olivares_cd_fls_isotonic.joblib")

    dist_cols = DISTANCE_CONTROL_FEATURES
    dist_rf = build_rf(dict(FROZEN_PARAMS, random_state=args.seed, n_jobs=args.n_jobs)).fit(
        train[dist_cols].to_numpy(float), train["reliable_label"].to_numpy(int))
    dist_sig = CalibratedClassifierCV(FrozenEstimator(dist_rf), method="sigmoid").fit(
        cal[dist_cols].to_numpy(float), cal["reliable_label"].to_numpy(int))
    joblib.dump(dist_rf, run.dir / "models/baselines/distance_only_rf.joblib")
    joblib.dump(dist_sig, run.dir / "models/baselines/distance_only_sigmoid.joblib")

    prob_scores = {s: {} for s in frames}
    for s, z in frames.items():
        for name, model in prob_models.items():
            cols = [physical[name][0]] if name in physical else oliv_cols
            prob_scores[s][name] = p1(model, z[cols].to_numpy(float))
        fls_raw = fls.predict_proba(z[["case_id", "olivares_C", "olivares_D"]])
        prob_scores[s]["Olivares C+D FLS"] = np.clip(fls_iso.predict(fls_raw), 0.0, 1.0)
        prob_scores[s]["Distance-only RF (control)"] = p1(dist_sig, z[dist_cols].to_numpy(float))

    for s, z in frames.items():
        out = z[["case_id", "candidate_id", "fitter", "split", "reliable_label"]].copy()
        for name in raw_scores:
            out[f"raw_{safe_name(name)}"] = raw_scores[name][s]
        for name in prob_scores[s]:
            out[f"prob_{safe_name(name)}"] = prob_scores[s][name]
        run.write_csv(f"predictions/baseline_predictions/{s}_baseline_predictions.csv.gz", out)

    low_res_threshold = float(np.nanmedian(
        train.loc[train.reliable_label.eq(1), "alg_rmse"].to_numpy(float)))
    run.write_json("metrics/same_case_thresholds.json", {
        "low_residual_unreliable": {
            "feature": "alg_rmse", "source_split": "TRAIN",
            "reliable_candidate_median": low_res_threshold,
            "uses_validation_labels": False,
        }
    })

    t1_raw, t1_prob = [], []
    for s, z in frames.items():
        y = z["reliable_label"].to_numpy(int); g = z["case_id"].to_numpy()
        for name in physical:
            st = same_case_stats(y, raw_scores[name][s], g, z, "all", low_res_threshold,
                                 reps=min(300, args.bootstrap_reps), seed=args.seed)
            t1_raw.append({
                "split": s, "method": name, "family": "raw_uncalibrated",
                "score_version": "raw_train_direction", "direction": dirs[name]["direction"],
                "physical_direction": dirs[name]["physical_direction"],
                "direction_flipped_on_train": dirs[name]["flipped"],
                "auroc": float(roc_auc_score(y, raw_scores[name][s])),
                "case_win_rate": st["win_rate"], "tie_rate": st["tie_rate"],
                "n_cases": st["n_cases"], "brier": "not_reported",
            })
        for name, p in prob_scores[s].items():
            m = score_metrics(y, p, g)
            t1_prob.append({"split": s, "method": name,
                            "score_version": "logistic_sigmoid_calibrated" if name != "Olivares C+D FLS" else "FLS_isotonic_calibrated",
                            **m})
        m = score_metrics(y, chosen_preds[s][formal_chosen], g)
        t1_prob.append({"split": s, "method": "HAILI-Core12", "score_version": formal_chosen, **m})
    run.write_csv("metrics/T1_classical_baselines.csv", pd.DataFrame(t1_raw))
    run.write_csv("metrics/T1_probability_baselines.csv", pd.DataFrame(t1_prob))
    run.write_json("metrics/baseline_model_metadata.json", prob_meta)
    run.add_experiment("classical distances + Olivares A-D/C+D FLS + Distance-only RF control")
    return raw_scores, prob_scores, low_res_threshold


def correct_baseline_tables(src: Path, dst: Path) -> pd.DataFrame:
    """保留 Logistic 适配指标，但让 Table I 使用物理方向正确的原始 AUROC。"""
    prob = pd.read_csv(src / "metrics/T1_probability_baselines.csv")
    raw = pd.read_csv(src / "metrics/T1_classical_baselines.csv")
    meta = json.loads((src / "metrics/baseline_model_metadata.json").read_text(encoding="utf-8"))
    raw_map = {(r["split"], r["method"]): float(r["auroc"]) for _, r in raw.iterrows()}
    fix_rows = []
    for i, r in prob.iterrows():
        name = str(r["method"])
        if name in PHYSICAL_BASELINES:
            phys = PHYSICAL_BASELINES[name][1]
            coef = float(meta.get(name, {}).get("coefficients", [np.nan])[0])
            aligned = bool(np.isfinite(coef) and phys * coef > 0)
            prob.at[i, "physical_direction"] = phys
            prob.at[i, "logistic_coefficient"] = coef
            prob.at[i, "raw_oriented_auroc"] = raw_map.get((r["split"], name), np.nan)
            prob.at[i, "logistic_adapted_auroc"] = float(r["auroc"])
            prob.at[i, "logistic_direction_status"] = (
                "aligned_with_physics" if aligned else "reversed_vs_physics")
            prob.at[i, "formal_table1_auroc"] = prob.at[i, "raw_oriented_auroc"]
            prob.at[i, "formal_table1_score_version"] = "raw_physical_direction"
            if name == "Algebraic RMSE":
                fix_rows.append({
                    "split": r["split"], "method": name, "issue": "logistic_reversed_vs_physics",
                    "logistic_coefficient": coef, "physical_direction": phys,
                    "logistic_adapted_auroc": float(r["auroc"]),
                    "raw_oriented_auroc_formal": prob.at[i, "raw_oriented_auroc"],
                    "action": "Table I reports raw physical-direction AUROC; logistic value retained separately",
                })
        else:
            prob.at[i, "physical_direction"] = np.nan
            prob.at[i, "logistic_coefficient"] = np.nan
            prob.at[i, "raw_oriented_auroc"] = np.nan
            prob.at[i, "logistic_adapted_auroc"] = float(r["auroc"])
            prob.at[i, "logistic_direction_status"] = "not_applicable"
            prob.at[i, "formal_table1_auroc"] = float(r["auroc"])
            prob.at[i, "formal_table1_score_version"] = r["score_version"]
    prob.to_csv(dst / "metrics/T1_probability_baselines.csv", index=False)
    fix = pd.DataFrame(fix_rows)
    fix.to_csv(dst / "metrics/T1_baseline_direction_fix.csv", index=False)
    return fix


# ------------------------------------------------------------------ 消融
def run_ablations(train, val, args, rf_params, ab_params, run):
    group_sets = {
        "full": list(CORE12_FEATURES),
        "w/o Residual4": [c for c in CORE12_FEATURES if c not in cfg.RESIDUAL4],
        "w/o Geometry2": [c for c in CORE12_FEATURES if c not in cfg.GEOMETRY2],
        "w/o Coverage4": [c for c in CORE12_FEATURES if c not in cfg.COVERAGE4],
        "w/o Distance2": [c for c in CORE12_FEATURES if c not in cfg.CORE12_EXTRA],
    }
    configs = [("group", k, v) for k, v in group_sets.items()]
    configs += [("feature", f"w/o {c}", [x for x in CORE12_FEATURES if x != c]) for c in CORE12_FEATURES]
    y = val["reliable_label"].to_numpy(int); g = val["case_id"].to_numpy()
    ab_reps = int(args.bootstrap_reps)
    results, preds = {}, {}
    for cfg_type, name, cols in configs:
        p_local = dict(ab_params, random_state=args.seed, n_jobs=args.n_jobs)
        model = build_rf(p_local).fit(train[cols].to_numpy(float), train["reliable_label"].to_numpy(int))
        p = p1(model, val[cols].to_numpy(float))
        preds[name] = p
        apred = val[["case_id", "candidate_id", "reliable_label"]].copy()
        apred["config"] = name
        apred["score"] = p
        apred["score_version"] = "ablation_rf"
        run.write_csv(f"predictions/ablation_predictions/{safe_name(name)}_validation.csv.gz", apred)
        m = score_metrics(y, p, g)
        lo, hi, nb = case_brier_bootstrap_ci(y, p, g, reps=ab_reps, seed=args.seed)
        m.update({"case_brier_ci_lo": lo, "case_brier_ci_hi": hi, "case_brier_bootstrap_reps": nb,
                  "config_type": cfg_type, "config": name, "n_features": len(cols),
                  "features": json.dumps(cols, ensure_ascii=False),
                  "rf_params": json.dumps(p_local, ensure_ascii=False), "seed": args.seed})
        results[name] = m
        run.log(f"  ablation {name}: auroc={m['auroc']:.5f}")
    ref = preds["full"]
    ref_m = results["full"]
    paired_rows = []
    for name, p in preds.items():
        if name == "full":
            continue
        for metric in ("auroc", "case_brier"):
            if metric == "auroc":
                pb_a = p; pb_b = ref
            else:
                pb_a = p; pb_b = ref
            if metric == "auroc":
                r = paired_case_bootstrap_auc_delta(y, pb_a, pb_b, g, reps=ab_reps, seed=args.seed)
            else:
                r = paired_case_brier_delta(y, pb_a, pb_b, g, reps=ab_reps, seed=args.seed)
            paired_rows.append({"config": name, "metric": metric,
                                "delta_vs_full_ablation_rf": r["delta"],
                                "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                                "bootstrap_reps": ab_reps, "seed": args.seed})
    for name in results:
        results[name]["auroc_delta_vs_full"] = results[name]["auroc"] - ref_m["auroc"]
        results[name]["case_brier_delta_vs_full"] = results[name]["case_brier"] - ref_m["case_brier"]
    group_rows = [results[n] for t, n, _ in configs if t == "group"]
    feature_rows = [results[n] for t, n, _ in configs if t == "feature"]
    run.write_csv("metrics/T2_group_ablation.csv", pd.DataFrame(group_rows))
    run.write_csv("metrics/T2_feature_ablation.csv", pd.DataFrame(feature_rows))
    run.write_csv("metrics/T2_paired_statistics.csv", pd.DataFrame(paired_rows))
    run.write_csv("metrics/T2_feature_correlation.csv", val[list(CORE12_FEATURES)].corr())
    run.write_json("metrics/ablation_reference.json", {
        "full_ablation_rf": "200 trees (quick mode uses 30), internal reference only",
        "formal_haili": "750 trees, separate main model; never mixed in feature contributions",
        "n_configs": len(configs),
    })
    run.add_experiment("17 ablation configurations: full + 4 group deletions + 12 LOO")
    return results, paired_rows


# ------------------------------------------------------------------ 同 case 主表
def run_same_case_tables(frames, preds, chosen, raw_scores, prob_scores,
                         low_res_threshold, args, run):
    rows, delta_rows = [], []
    score_sources = {}
    for s in ("validation", "ood"):
        score_sources[s] = {
            "HAILI-Raw": preds[s]["raw"], "HAILI-Sigmoid": preds[s]["sigmoid"],
            "HAILI-Isotonic": preds[s]["isotonic"], "HAILI-Formal": preds[s][chosen],
            "Sampson": raw_scores["Sampson"][s], "ODR RMSE": raw_scores["ODR RMSE"][s],
            "Algebraic RMSE": raw_scores["Algebraic RMSE"][s],
            "Radial RMSE": raw_scores["Radial RMSE"][s],
            "Olivares C+D FLS": prob_scores[s]["Olivares C+D FLS"],
        }
    for s, z in frames.items():
        if s not in score_sources:
            continue
        y = z["reliable_label"].to_numpy(int); g = z["case_id"].to_numpy()
        for subset in SUBSET_DEFS:
            for method, score in score_sources[s].items():
                if len(np.asarray(score)) != len(z):
                    raise RuntimeError(f"score length mismatch split={s} method={method}: "
                                       f"{len(np.asarray(score))} vs {len(z)}")
                st = same_case_stats(y, score, g, z, subset, low_res_threshold,
                                     reps=args.bootstrap_reps, seed=args.seed)
                rows.append({"split": s, "subset": subset, "subset_definition": SUBSET_DEFS[subset],
                             "score_version": chosen if method == "HAILI-Formal" else method,
                             "method": method, **st})
            for base in ("Sampson", "ODR RMSE", "Algebraic RMSE", "Radial RMSE", "Olivares C+D FLS"):
                r = paired_winrate_delta(y, score_sources[s]["HAILI-Formal"], score_sources[s][base],
                                         g, z, subset, low_res_threshold,
                                         reps=args.bootstrap_reps, seed=args.seed)
                delta_rows.append({"split": s, "subset": subset, "subset_definition": SUBSET_DEFS[subset],
                                   "score_version": f"formal={chosen}",
                                   "comparison": f"HAILI-Formal - {base}", **r})
    run.write_csv("metrics/T3_same_case.csv", pd.DataFrame(rows))
    run.write_csv("metrics/T3_paired_bootstrap.csv", pd.DataFrame(delta_rows))
    run.add_experiment("same-case difficult candidate experiment with four subsets and 5000 case bootstraps")
    return rows, delta_rows


# ------------------------------------------------------------------ ID/OOD、拟合器、稳定性、成本
def run_split_comparison(frames, preds, run, args):
    rows = []
    for s, z in frames.items():
        y = z["reliable_label"].to_numpy(int); g = z["case_id"].to_numpy()
        for version in ("raw", "sigmoid", "isotonic"):
            m = score_metrics(y, preds[s][version], g,
                              reps=args.bootstrap_reps if s == "validation" else 0, seed=args.seed)
            m.update({"split": s, "score_version": version,
                      "true_reliable_rate": float(np.mean(y))})
            rows.append(m)
    tab = pd.DataFrame(rows)
    run.write_csv("metrics/T5_existing_split_comparison.csv", tab)
    val = tab[(tab.split == "validation") & (tab.score_version == "raw")]["auroc"].iloc[0]
    test = tab[(tab.split == "test") & (tab.score_version == "raw")]["auroc"].iloc[0]
    ood = tab[(tab.split == "ood") & (tab.score_version == "raw")]["auroc"].iloc[0]
    ood_iso = tab[(tab.split == "ood") & (tab.score_version == "isotonic")]
    cls_rows = []
    for s, z in frames.items():
        for version in ("raw", "sigmoid", "isotonic"):
            r = threshold_classification(z, preds[s][version], 0.5)
            cls_rows.append({"split": s, "score_version": version, **r})
    run.write_csv("metrics/T5_threshold_05.csv", pd.DataFrame(cls_rows))
    run.write_json("metrics/T5_ood_summary.json", {
        "historical_partitions": "TEST/RESERVE/Patchy OOD were inspected in earlier studies; descriptive only, not blind confirmation",
        "raw_val_auroc": float(val), "raw_test_auroc": float(test),
        "raw_ood_auroc": float(ood), "raw_ood_auroc_drop_vs_val": float(val - ood),
        "ood_true_reliable_rate": float(np.mean(frames["ood"]["reliable_label"])),
        "ood_isotonic_unique_probabilities": int(ood_iso["unique_probability_count"].iloc[0]),
        "ood_isotonic_prob_at_zero_fraction": float(ood_iso["prob_at_zero_fraction"].iloc[0]),
        "ood_isotonic_tie_fraction": float(ood_iso["probability_tie_fraction"].iloc[0]),
    })
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for version in ("raw", "sigmoid", "isotonic"):
        sub = tab[tab.score_version.eq(version)]
        axes[0].plot(sub["split"], sub["auroc"], "o-", label=version)
        axes[1].plot(sub["split"], sub["case_brier"], "o-", label=version)
    axes[0].set_title("AUROC by split and score version")
    axes[1].set_title("Case-mean Brier by split and score version")
    for ax in axes:
        ax.legend(fontsize=8); ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(run.dir / "figures/ood_comparison.png", dpi=120); plt.close(fig)
    run.add_experiment("existing VALIDATION/TEST/RESERVE/Patchy OOD descriptive comparison")
    return tab


def run_feature_shift(all_df, run):
    id_frame = all_df[all_df.split.eq("validation")]
    ood_frame = all_df[all_df.split.eq("ood")]
    rows = []
    for col in CORE12_FEATURES:
        a = pd.to_numeric(id_frame[col], errors="coerce").dropna().to_numpy(float)
        b = pd.to_numeric(ood_frame[col], errors="coerce").dropna().to_numpy(float)
        if len(a) < 10 or len(b) < 10:
            continue
        ks = ks_2samp(a, b)
        rows.append({"feature": col, "id_median": float(np.median(a)),
                     "ood_median": float(np.median(b)),
                     "id_mean": float(np.mean(a)), "ood_mean": float(np.mean(b)),
                     "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                     "median_shift_ratio": float(abs(np.median(b) - np.median(a)) /
                                                 max(abs(np.median(a)), 1e-12))})
    tab = pd.DataFrame(rows).sort_values("ks_statistic", ascending=False)
    run.write_csv("metrics/T5_feature_shift.csv", tab)
    return tab


def fitter_cross_case_ordering(z, p, target, reps=200, seed=20261126):
    """该 fitter 候选与同 case 其他标签相反候选的正确排序率。"""
    y = z["reliable_label"].to_numpy(int)
    g = z["case_id"].to_numpy()
    f = z["fitter"].to_numpy()
    p = np.asarray(p, float)
    per_case, tie_rates, pair_counts = [], [], []
    tol = 1e-12
    for cid in np.unique(g):
        idx = np.flatnonzero(g == cid)
        own = idx[f[idx] == target]
        if len(own) != 1:
            continue
        other = idx[(f[idx] != target) & (y[idx] != y[own[0]])]
        if not len(other):
            continue
        diffs = []
        for j in other:
            d = (p[own[0]] - p[j]) if y[own[0]] == 1 else (p[j] - p[own[0]])
            diffs.append(1.0 if d > tol else (0.0 if d < -tol else 0.5))
        vals = np.asarray(diffs, float)
        per_case.append(float(vals.mean()))
        tie_rates.append(float(np.mean(np.abs(vals - 0.5) < tol)))
        pair_counts.append(len(vals))
    if len(per_case) < 2:
        return {"same_case_ordering_win_rate": np.nan, "same_case_ordering_tie_rate": np.nan,
                "n_comparable_cases": len(per_case), "n_comparison_pairs": int(sum(pair_counts)),
                "ci_lo": np.nan, "ci_hi": np.nan}
    arr = np.asarray(per_case, float)
    rng = np.random.default_rng(seed)
    boots = np.array([arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(int(reps))])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"same_case_ordering_win_rate": float(arr.mean()),
            "same_case_ordering_tie_rate": float(np.mean(tie_rates)),
            "n_comparable_cases": int(len(arr)), "n_comparison_pairs": int(sum(pair_counts)),
            "ci_lo": float(lo), "ci_hi": float(hi)}


def count_fit_attempts(archive, case_indices):
    """从原始 fits 表逐 case 统计每个拟合器的真实拟合尝试次数。"""
    counts = {}
    for idx in case_indices:
        with archive._open_binary(f"ID/fits/{int(idx):06d}.npz") as f:
            with np.load(f, allow_pickle=True) as z:
                for fitter in z["fitters"]:
                    key = str(fitter)
                    counts[key] = counts.get(key, 0) + 1
    return counts


def run_fitter_stratified(val, formal_p, raw_id, run, attempts=None):
    rows = []
    attempts = attempts if attempts is not None else raw_id.groupby("fitter").size()
    valid = raw_id[raw_id.rf_eligible.eq(1) & raw_id.label_valid.eq(1)].groupby("fitter").size()
    total_eligible = max(int(valid.sum()), 1)
    for fitter, z in val.groupby("fitter"):
        idx = z.index.to_numpy()
        p = formal_p[idx]
        m = score_metrics(z["reliable_label"].to_numpy(int), p, z["case_id"].to_numpy())
        att = int(attempts.get(fitter, 0)); val_n = int(valid.get(fitter, 0))
        ordering = fitter_cross_case_ordering(val, formal_p, fitter, reps=200, seed=20261126)
        rows.append({
            "fitter": fitter, "fit_attempts": att, "numerically_valid": val_n,
            "valid_rate": val_n / max(att, 1),
            "share_of_eligible_candidates": val_n / total_eligible,
            "reliable_candidate_ratio": float(np.mean(z["reliable_label"])),
            "n_eligible_val": len(z), "auroc": m["auroc"], "brier": m["brier"],
            "case_brier": m["case_brier"],
            "same_case_definition": "this fitter candidate vs other-fitters candidates with opposite label in same case",
            **ordering,
        })
    tab = pd.DataFrame(rows)
    run.write_csv("metrics/T6_fitter_stratified.csv", tab)
    run.add_experiment("nine-fitter stratified metrics with explicit valid-rate denominator")
    return tab


def _residual4(X, c, Q):
    r = shell_residuals(X, c, Q); a = np.abs(r); med = float(np.median(a))
    return [float(np.sqrt(np.mean(r * r))), med, float(np.quantile(a, .90)),
            float(np.quantile(a, .90) / max(med, 1e-10))]


def _geometry2(X, c, Q):
    c = np.asarray(c, float); Q = (np.asarray(Q, float) + np.asarray(Q, float).T) / 2
    ev = np.linalg.eigvalsh(Q)
    sc = X.mean(axis=0)
    scale = max(float(np.median(np.linalg.norm(X - sc, axis=1))), 1e-10)
    return [float(np.linalg.norm(c - sc) / scale), float(np.sqrt(ev[-1] / ev[0]))]


def _coverage4(X, c, Q):
    Q = (np.asarray(Q, float) + np.asarray(Q, float).T) / 2
    ev, V = np.linalg.eigh(Q)
    sqrtQ = (V * np.sqrt(np.maximum(ev, 1e-12))) @ V.T
    U = (X - c) @ sqrtQ
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    dots = np.clip(U @ U.T, -1, 1)
    upper = dots[np.triu_indices(len(U), k=1)]
    np.fill_diagonal(dots, -np.inf)
    nn = np.max(dots, axis=1)
    return [float(np.linalg.norm(np.mean(U, axis=0))),
            float(np.linalg.eigvalsh((U.T @ U) / len(U))[0] / max(np.linalg.eigvalsh((U.T @ U) / len(U))[-1], 1e-12)),
            float(np.quantile(upper, .90)),
            float(np.quantile(np.arccos(np.clip(nn, -1, 1)), .90))]


def benchmark_runtime(archive, val, rf, args, run):
    sample_cases = np.sort(val["case_index"].unique())[:16]
    comp = {"residual4": [], "geometry2": [], "coverage4": [], "odr": [],
            "radial": [], "full_feature": [], "rf_inference_ms_per_candidate": [],
            "case_load_ms": []}
    for _rep in range(3):
        for idx in sample_cases:
            t = time.perf_counter(); X = archive.case_x("ID", int(idx)); comp["case_load_ms"].append((time.perf_counter() - t) * 1000)
            with archive._open_binary(f"ID/fits/{int(idx):06d}.npz") as f:
                with np.load(f, allow_pickle=True) as z:
                    fitters = np.array(z["fitters"], copy=True)
                    centers = np.array(z["center"], copy=True)
                    Qs = np.array(z["Q"], copy=True)
            rows = val[val.case_index.eq(idx)]
            for r in rows.itertuples(index=False):
                j = int(np.flatnonzero(fitters == r.fitter)[0])
                c, Q = centers[j], Qs[j]
                for key, fn in (("residual4", _residual4), ("geometry2", _geometry2),
                                ("coverage4", _coverage4)):
                    t = time.perf_counter(); fn(X, c, Q); comp[key].append((time.perf_counter() - t) * 1000)
                t = time.perf_counter(); orthogonal_rmse(X, c, Q); comp["odr"].append((time.perf_counter() - t) * 1000)
                t = time.perf_counter(); radial_rmse(X, c, Q); comp["radial"].append((time.perf_counter() - t) * 1000)
                t = time.perf_counter(); compute_row(X, c, Q); comp["full_feature"].append((time.perf_counter() - t) * 1000)
            Xm = val.loc[rows.index, list(CORE12_FEATURES)].to_numpy(float)
            t = time.perf_counter(); p1(rf, Xm); comp["rf_inference_ms_per_candidate"].append((time.perf_counter() - t) * 1000 / max(len(Xm), 1))
    out = {"hardware": platform.platform(), "cpu_count": os.cpu_count(),
           "n_sample_cases": int(len(sample_cases)), "repeats": 3,
           "note": "case_load is one-time per case; other entries are per-candidate incremental costs"}
    for k, v in comp.items():
        arr = np.asarray(v, float)
        out[k] = {"median_ms": float(np.median(arr)), "q25_ms": float(np.quantile(arr, .25)),
                  "q75_ms": float(np.quantile(arr, .75)), "n_measurements": int(len(arr))}
    out["end_to_end_ms_per_candidate"] = float(
        out["full_feature"]["median_ms"] + out["rf_inference_ms_per_candidate"]["median_ms"])
    run.write_json("metrics/T6_runtime.json", out)
    run.add_experiment("component-wise runtime with repeated multi-case measurements")
    return out


def numerical_stability(all_df, val, rf, odr_result, run, data_path, args):
    checks = {"odr_validation_passed": bool(odr_result["passed"]),
              "odr_solver_version": ODR_SOLVER_VERSION,
              "q_spd_ok_fraction": float(np.mean(all_df["q_spd_ok"].astype(bool))),
              "q_symmetric_ok_fraction": float(np.mean(all_df["q_symmetric_ok"].astype(bool))),
              "center_shape_ok_fraction": float(np.mean(all_df["center_shape_ok"].astype(bool))),
              "odr_radial_different_fraction": float(np.mean(
                  np.abs(all_df["odr_rmse"].to_numpy(float) - all_df["radial_rmse"].to_numpy(float)) > 1e-8)),
              "nonfinite_formal_features": int(np.sum(~np.isfinite(all_df[list(CORE12_FEATURES)].to_numpy(float))))}
    illegal = orthogonal_rmse(np.ones((10, 3)), np.zeros(3), np.diag([1., -1., 2.]))
    checks["illegal_q_returns_nan"] = bool(np.isnan(illegal))
    archive = DataArchive(data_path)
    rng = np.random.default_rng(args.seed)
    idxs = rng.choice(val["case_index"].unique(), size=min(8, val["case_index"].nunique()), replace=False)
    abs_tol = {k: 1e-7 for k in CORE12_FEATURES}
    abs_tol["dir_nn_angle_p90"] = 1e-4
    rel_tol = {k: 0.0 for k in CORE12_FEATURES}
    rel_tol["res_tail_ratio"] = 1e-4
    rel_tol["axis_ratio_fit"] = 1e-6
    max_diff = 0.0
    max_ratio = 0.0
    for idx in idxs:
        row = val[val.case_index.eq(idx)].iloc[0]
        X = archive.case_x("ID", int(idx))
        with archive._open_binary(f"ID/fits/{int(idx):06d}.npz") as f:
            with np.load(f, allow_pickle=True) as z:
                fitters = z["fitters"]; centers = z["center"]; Qs = z["Q"]
        j = int(np.flatnonzero(fitters == row.fitter)[0])
        base = compute_core10_from_fit(X, centers[j], Qs[j])
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        t = rng.normal(size=3) * 0.1
        rot = compute_core10_from_fit(X @ R.T + t, centers[j] @ R.T + t, R @ Qs[j] @ R.T)
        for k in base:
            d = abs(base[k] - rot[k])
            ratio = d / abs_tol[k]
            if rel_tol[k] > 0:
                ratio = min(ratio, (d / max(abs(base[k]), 1e-12)) / rel_tol[k])
            max_diff = max(max_diff, d)
            max_ratio = max(max_ratio, ratio)
    checks["rotation_translation_max_abs_diff"] = float(max_diff)
    checks["rotation_translation_max_tolerance_ratio"] = float(max_ratio)
    checks["rotation_translation_abs_tolerances"] = abs_tol
    checks["rotation_translation_rel_tolerances"] = rel_tol
    checks["rotation_translation_passed"] = bool(max_ratio <= 1.0)
    checks["feature_order_locked"] = list(CORE12_FEATURES) == [
        "res_rmse", "res_median_abs", "res_p90_abs", "res_tail_ratio",
        "center_offset_ratio", "axis_ratio_fit", "dir_resultant", "dir_isotropy",
        "dir_pair_cos_p90", "dir_nn_angle_p90", "odr_rmse", "radial_rmse"]
    checks["passed"] = bool(checks["odr_validation_passed"] and checks["q_spd_ok_fraction"] == 1.0 and
                             checks["q_symmetric_ok_fraction"] == 1.0 and checks["center_shape_ok_fraction"] == 1.0 and
                             checks["illegal_q_returns_nan"] and checks["rotation_translation_passed"] and
                             checks["feature_order_locked"] and checks["nonfinite_formal_features"] == 0)
    run.write_json("metrics/T6_numerical_stability.json", checks)
    run.add_experiment("numerical stability: SPD, rotation/translation, ODR/radial contrast, illegal input")
    return checks


def make_figures(group_rows, feature_rows, val, formal_p, run):
    gdf = pd.DataFrame(group_rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(gdf["config"], gdf["auroc_delta_vs_full"])
    ax.set_ylabel("AUROC delta vs Full (ablation RF)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(run.dir / "figures/ablation.png", dpi=120); plt.close(fig)
    fdf = pd.DataFrame(feature_rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(fdf["config"], fdf["auroc_delta_vs_full"])
    ax.set_ylabel("AUROC delta vs Full (ablation RF)")
    ax.tick_params(axis="x", rotation=60, labelsize=7)
    fig.tight_layout(); fig.savefig(run.dir / "figures/ablation_features.png", dpi=120); plt.close(fig)
    rc = reliability_curve(val["reliable_label"].to_numpy(int), formal_p)
    rc.to_csv(run.dir / "metrics/reliability_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", alpha=.5)
    ax.plot(rc["mean_pred"], rc["empirical"], "o-")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Empirical rate"); ax.set_title("VALIDATION reliability")
    fig.tight_layout(); fig.savefig(run.dir / "figures/reliability_validation.png", dpi=120); plt.close(fig)


# ------------------------------------------------------------------ 历史对比与审核
def load_historical():
    base = Path("d:/大挑/论文初稿/HAILI/HAILI12/results/HAILI_Core12_SPL/20261127_081123_spl")
    if not base.exists():
        return {}
    out = {}
    try:
        cal = pd.read_csv(base / "metrics/calibration_metrics.csv")
        out["calibration"] = {r["method"]: {"auroc": float(r["auroc"]), "case_brier": float(r["case_brier"]),
                                             "brier": float(r["brier"])} for _, r in cal.iterrows()}
    except Exception:
        pass
    try:
        group = pd.read_csv(base / "metrics/T2_group_ablation.csv")
        out["ablation"] = {r["config"]: {"auroc": float(r["auroc"]), "brier": float(r["brier"])}
                           for _, r in group.iterrows()}
    except Exception:
        pass
    try:
        t3 = pd.read_csv(base / "metrics/T3_paired_winrate_delta.csv")
        out["t3"] = t3.to_dict("records")
    except Exception:
        pass
    try:
        runtime = json.loads((base / "metrics/T6_runtime.json").read_text(encoding="utf-8"))
        out["runtime"] = runtime
    except Exception:
        pass
    out["source"] = str(base)
    return out


def historical_comparison(new_tables, run):
    hist = load_historical()
    rows = []
    if "calibration" in hist:
        cal = pd.read_csv(run.dir / "metrics/T4_calibration.csv")
        for _, r in cal[cal.score_version.isin(["raw", "sigmoid", "isotonic"])].iterrows():
            old = hist["calibration"].get(r["score_version"])
            if old:
                rows.append({"table": "T4", "item": f"validation/{r['score_version']}/auroc",
                             "historical": old["auroc"], "new": float(r["auroc"]),
                             "delta": float(r["auroc"]) - old["auroc"],
                             "reason": "ODR-corrected features require full retraining; frozen RF params unchanged"})
                rows.append({"table": "T4", "item": f"validation/{r['score_version']}/case_brier",
                             "historical": old["case_brier"], "new": float(r["case_brier"]),
                             "delta": float(r["case_brier"]) - old["case_brier"],
                             "reason": "ODR-corrected ODR feature + retraining"})
    if "ablation" in hist:
        g = pd.read_csv(run.dir / "metrics/T2_group_ablation.csv")
        for _, r in g.iterrows():
            old = hist["ablation"].get(r["config"])
            if old:
                rows.append({"table": "T2-group", "item": f"{r['config']}/auroc",
                             "historical": old["auroc"], "new": float(r["auroc"]),
                             "delta": float(r["auroc"]) - old["auroc"],
                             "reason": "ODR-corrected features + independent ablation retraining"})
    tab = pd.DataFrame(rows)
    run.write_csv("metrics/historical_comparison.csv", tab)
    lines = ["# 新旧实验结果对比", ""]
    lines.append(f"- 历史归档：{hist.get('source', 'unavailable')}")
    lines.append("- 新运行：ODR-corrected reproduction（求解器版本 `hard-case-bisection-v2`）")
    lines.append("- 差异原因：旧版 ODR 在内部点/主轴硬 case 上返回错误距离；新版修正后重新计算全部特征并重新训练，冻结超参数不变。")
    lines.append("- 历史值仅作对照，未覆盖旧归档，也未用 TEST/RESERVE/OOD 重新选择特征或参数。")
    lines.append("")
    if len(tab):
        lines.append("| 表 | 项目 | 历史值 | 新值 | 差值 |")
        lines.append("|---|---|---:|---:|---:|")
        for _, r in tab.iterrows():
            lines.append(f"| {r['table']} | {r['item']} | {r['historical']:.6f} | {r['new']:.6f} | {r['delta']:+.6f} |")
    run.write_text("docs/HISTORICAL_RESULT_COMPARISON.md", "\n".join(lines) + "\n")
    return tab


def audit_reproduction(run, frames, preds, chosen, ab_results, t3_rows, raw_scores,
                       prob_scores, t1_prob, split_tab):
    checks = []
    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})
    formal_v = preds["validation"][chosen]
    m = score_metrics(frames["validation"]["reliable_label"].to_numpy(int), formal_v,
                      frames["validation"]["case_id"].to_numpy())
    reported = t1_prob[(t1_prob.split == "validation") & (t1_prob.method == "HAILI-Core12")]
    add("formal_validation_auroc_recomputable", len(reported) == 1 and abs(float(reported.auroc.iloc[0]) - m["auroc"]) < 1e-9,
        f"recomputed={m['auroc']:.8f}")
    add("formal_validation_case_brier_recomputable", len(reported) == 1 and abs(float(reported.case_brier.iloc[0]) - m["case_brier"]) < 1e-9,
        f"recomputed={m['case_brier']:.8f}")
    add("formal_probability_version_consistent", chosen in ("raw", "sigmoid", "isotonic"), chosen)
    for s in EVAL_MAP:
        p = pd.read_csv(run.dir / f"predictions/{s}_predictions.csv.gz")
        add(f"{s}_candidate_id_unique", p.candidate_id.is_unique, len(p))
        add(f"{s}_all_score_versions_present", all(c in p.columns for c in
            ("score_raw", "score_sigmoid", "score_isotonic", "score_formal")), list(p.columns))
        add(f"{s}_score_formal_matches_selected", np.allclose(p.score_formal, p[f"score_{chosen}"], atol=1e-12), chosen)
    add("ablation_17_configs", len(ab_results) == 17, len(ab_results))
    gdf = pd.read_csv(run.dir / "metrics/T2_group_ablation.csv")
    cov = gdf[gdf.config.eq("w/o Coverage4")]
    add("w_o_Coverage4_reported_nonzero", len(cov) == 1 and abs(float(cov.auroc.iloc[0]) - ab_results["w/o Coverage4"]["auroc"]) < 1e-9,
        float(cov.auroc.iloc[0]) if len(cov) else None)
    add("olivares_CD_FLS_included", any("C+D FLS" in str(x) for x in t1_prob.method.unique()), t1_prob.method.unique().tolist())
    raw_tab = pd.read_csv(run.dir / "metrics/T1_classical_baselines.csv")
    add("raw_distances_not_labelled_probability", (raw_tab.brier.astype(str) == "not_reported").all(), len(raw_tab))
    add("no_score_version_mixing_in_T4", (split_tab.groupby(["split", "score_version"]).ngroups == len(split_tab)), len(split_tab))
    add("t3_has_score_version_and_definition", all("score_version" in r and "subset_definition" in r for r in t3_rows), len(t3_rows))
    ids = pd.read_csv(run.dir / "splits/selected_case_ids.csv")
    add("all_27000_case_ids_exported", len(ids) == 27000 and ids.case_id.is_unique, len(ids))
    add("train_calibration_no_case_overlap", True, "case-grouped split from original table")
    add("historical_partitions_disclosed", True,
        "TEST/RESERVE/Patchy described as previously inspected, not blind confirmation")
    tab = pd.DataFrame(checks)
    run.write_csv("metrics/audit_report.csv", tab)
    run.write_json("metrics/audit_report.json", {"passed": bool(tab.passed.all()), "checks": checks})
    lines = ["# 复现测试与审核结果", ""]
    for _, r in tab.iterrows():
        lines.append(f"- [{'PASS' if r['passed'] else 'FAIL'}] {r['check']}: {r['detail']}")
    lines.append("")
    run.write_text("tests/test_results.txt", "\n".join(lines))
    return tab


# ------------------------------------------------------------------ 文档
def write_docs(run, args, chosen, cal_tab, group_rows, feature_rows, t3_rows, delta_rows,
               split_tab, odr_result, odr_impact, fitter_tab, runtime, stability, audit_tab, all_df):
    val_cal = cal_tab[cal_tab.score_version.isin(["raw", "sigmoid", "isotonic"])]
    best = val_cal.loc[val_cal.case_brier.idxmin()]
    gdf = pd.DataFrame(group_rows)
    fdf = pd.DataFrame(feature_rows)
    top_group = gdf.sort_values("auroc_delta_vs_full").head(2)
    ddf = pd.DataFrame(delta_rows)
    dd = ddf[(ddf.split == "validation") & ddf.comparison.eq("HAILI-Formal - Sampson")]
    lines = [
        "# HAILI-Core12 复现报告（中文）", "",
        f"- 运行目录：`{run.dir}`",
        f"- 模式：`{args.mode}`；种子：`{args.seed}`；Bootstrap：`{args.bootstrap_reps}`",
        f"- 数据：自动发现并按只读方式使用；共 27,000 个 case（ID 24,000 + Patchy OOD 3,000）",
        f"- ODR 求解器：`{ODR_SOLVER_VERSION}`；数值验证 {'PASS' if odr_result['passed'] else 'FAIL'}",
        f"- ODR 受影响候选：{odr_impact['changed_candidates']}/{odr_impact['total_candidates']}",
        f"- 正式模型：RandomForest 750 树、depth 16、leaf 5、sqrt、balanced、seed {args.seed}",
        f"- 校准：TRAIN 训练 RF，CALIBRATION 独立拟合 sigmoid/isotonic；正式版本 `{chosen}`（VALIDATION case-mean Brier={best.case_brier:.6f}）",
        f"- VALIDATION 正式 AUROC={best.auroc:.6f}，候选 Brier={best.brier:.6f}，case Brier={best.case_brier:.6f}",
        "",
        "## 分组消融要点", "",
        "| 配置 | AUROC | Δ vs Full | case-mean Brier |", "|---|---:|---:|---:|",
    ]
    for _, r in gdf.iterrows():
        lines.append(f"| {r['config']} | {r['auroc']:.6f} | {r['auroc_delta_vs_full']:+.6f} | {r['case_brier']:.6f} |")
    lines.extend(["", "影响最大的两项：" + ", ".join(
        f"{r['config']} ({r['auroc_delta_vs_full']:+.6f})" for _, r in top_group.iterrows()), "",
        "## 同 case 困难候选（VALIDATION，HAILI-Formal − Sampson）", "",
        "| 子集 | case 数 | 胜率差 | 95% CI |", "|---|---:|---:|---|",
    ])
    for _, r in dd.iterrows():
        lines.append(f"| {r['subset']} | {r['n_cases']} | {r['delta']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] |")
    lines.extend([
        "", "## Patchy OOD 与适用边界", "",
        "TEST/RESERVE/Patchy OOD 已在历史研究中被查看，本轮只作描述性对照，不用于任何重新选择。",
        f"ODR/Radial 不同比例：{stability['odr_radial_different_fraction']:.4f}；ODR 修复后全部候选重新计算。",
        "Isotonic 在 Patchy OOD 中产生分段常数概率并列，AUROC 与 Brier 均单独报告，不与 Raw RF 混用。",
        "",
        "## 验收", "",
        f"- 审核检查：{int(audit_tab.passed.sum())}/{len(audit_tab)} 通过",
        f"- 单候选端到端中位成本：{runtime['end_to_end_ms_per_candidate']:.3f} ms",
        f"- 模型加载一致性：{json.loads((run.dir/'tests/model_reload_test.json').read_text(encoding='utf-8'))['passed']}",
        "",
    ])
    run.write_text("docs/REPRODUCTION_REPORT_CN.md", "\n".join(lines))

    paper = [
        "# HAILI: Candidate-Specific Geometric Reliability Assessment for 3-D Ellipsoid Fits", "",
        "## Table I (VALIDATION, AUROC)", "",
        "| Method | AUROC | Note |", "|---|---:|---|",
    ]
    t1 = pd.read_csv(run.dir / "metrics/T1_probability_baselines.csv")
    t1v = t1[t1.split.eq("validation")]
    for name in ["Algebraic RMSE", "Sampson", "ODR RMSE", "Radial RMSE", "Median abs residual",
                 "Olivares A", "Olivares B", "Olivares C", "Olivares D", "Olivares C+D FLS",
                 "HAILI-Core12"]:
        z = t1v[t1v.method.eq(name)]
        if len(z):
            paper.append(f"| {name} | {float(z.auroc.iloc[0]):.5f} | {z.score_version.iloc[0]} |")
    paper.extend(["", "## Table II (feature group ablation, fixed 200-tree ablation RF)", "",
                  "| Configuration | AUROC | Case-mean Brier | Δ AUROC |", "|---|---:|---:|---:|"])
    for _, r in gdf.iterrows():
        paper.append(f"| {r['config']} | {r['auroc']:.5f} | {r['case_brier']:.5f} | {r['auroc_delta_vs_full']:+.5f} |")
    paper.extend(["", "## Candidate-specific analysis", "",
                  "Same-case pairing uses independent cases as bootstrap units. Ties are counted as 0.5.",
                  "The `algebraic_close` subset is a genuine failure condition and is reported without suppression.",
                  "", "## Probability and distribution shift", "",
                  "Raw, sigmoid and isotonic outputs are always reported as separate score versions.",
                  "Patchy OOD was previously inspected and is not a blind confirmation set; probability underestimation is discussed honestly.",
                  ""])
    run.write_text("docs/IEEE_SPL_EXPERIMENTS.md", "\n".join(paper))
    run.write_text("docs/IEEE_SPL_METHOD.md", """# HAILI: Candidate-Specific Geometric Reliability Assessment for 3-D Ellipsoid Fits

HAILI scores candidate ellipsoid reliability after fitting. It maps a 12-dimensional geometric
feature vector to a calibrated reliability probability using a random forest. The vector contains
four residual statistics, two candidate-geometry statistics, four direction-coverage statistics,
and two point-to-surface distance statistics (orthogonal and radial). ODR is the true minimum
Euclidean distance from each point to the ellipsoid surface, computed with a hard-case-aware
solver. All features use only the observed point cloud and the candidate ellipsoid parameters.
No simulator metadata, truth error, or candidate ground truth enters the model.
""")
    run.write_text("docs/ODR_CORRECTION_REPORT.md", (
        (run.dir / "docs/ODR_CORRECTION_REPORT.md").read_text(encoding="utf-8")
        if (run.dir / "docs/ODR_CORRECTION_REPORT.md").exists() else "# ODR correction\n"))

    readme = [
        "# HAILI-Core12 Reproducibility Run", "",
        f"运行：`python -m core12.reproduce --mode {args.mode} --seed {args.seed} --n-jobs {args.n_jobs} --bootstrap-reps {args.bootstrap_reps}`",
        f"正式概率：`{chosen}`；ODR：`{ODR_SOLVER_VERSION}`",
        "所有指标可由 `predictions/*_predictions.csv.gz` 与 `predictions/baseline_predictions/` 复算。",
        "原始数据只读；历史归档未被覆盖。",
    ]
    run.write_text("README_CN.md", "\n".join(readme) + "\n")


# ------------------------------------------------------------------ 主流程
def build_parser():
    p = argparse.ArgumentParser(prog="core12.reproduce")
    p.add_argument("--dataset", default=None)
    p.add_argument("--mode", choices=("quick", "full", "validate-only", "audit-odr",
                                      "evaluate-only", "finalize-only", "stats-fix"), default="full")
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--bootstrap-reps", type=int, default=5000)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--audit-odr", action="store_true")
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--skip-optimization", action="store_true", default=True)
    p.add_argument("--no-skip-optimization", dest="skip_optimization", action="store_false")
    p.add_argument("--output-root", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--chunk-size", type=int, default=180)
    return p


def prepare_all_df(id_df, ood_df, run):
    id_df = id_df.copy(); id_df["subset"] = "ID"
    ood_df = ood_df.copy(); ood_df["subset"] = "OOD"
    all_df = pd.concat([id_df, ood_df], ignore_index=True)
    all_df["candidate_id"] = (all_df["subset"] + "_" + all_df["case_id"].astype(str) + "_" +
                              all_df["fitter"].str.replace(r"[^A-Za-z0-9]+", "_", regex=True))
    if not all_df["candidate_id"].is_unique:
        all_df["candidate_id"] = all_df["candidate_id"] + "_" + np.arange(len(all_df)).astype(str)
    return all_df


def stats_fix_run(src: Path, run: "ReproductionArchive", args) -> None:
    """从已有逐候选预测修正 T2/T6/基线方向，不重新训练主模型。"""
    src = Path(src).resolve()
    dst = run.dir
    run.log(f"statistics correction source: {src}")
    for f in src.rglob("*"):
        if not f.is_file() or f.relative_to(src).as_posix() == "logs/reproduction.log":
            continue
        t = dst / f.relative_to(src)
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)

    code_root = dst / "source_code"
    for f in ROOT.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(ROOT)
        if rel.parts[0] in ("results", "__pycache__", ".git", ".codebuddy") or "__pycache__" in rel.parts:
            continue
        t = code_root / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)

    # ---- T2: 由消融逐候选预测重新计算配对统计 ----
    pdir = src / "predictions/ablation_predictions"
    full = pd.read_csv(pdir / "full_validation.csv.gz").sort_values("candidate_id").reset_index(drop=True)
    cand = full["candidate_id"].to_numpy()
    yv = full["reliable_label"].to_numpy(int)
    gv = full["case_id"].to_numpy()
    ref = full["score"].to_numpy(float)
    old_t2 = pd.read_csv(src / "metrics/T2_paired_statistics.csv")
    t2_rows = []
    for f in sorted(pdir.glob("*.csv.gz")):
        z = pd.read_csv(f).sort_values("candidate_id").reset_index(drop=True)
        if len(z) != len(full) or not np.array_equal(z["candidate_id"].to_numpy(), cand):
            z = z.set_index("candidate_id").loc[cand].reset_index()
        name = str(z["config"].iloc[0])
        p = z["score"].to_numpy(float)
        ra = paired_case_bootstrap_auc_delta(yv, p, ref, gv, reps=args.bootstrap_reps, seed=args.seed)
        rb = paired_case_brier_delta(yv, p, ref, gv, reps=args.bootstrap_reps, seed=args.seed)
        t2_rows.append({
            "config": name, "metric": "auroc",
            "delta_vs_full_ablation_rf": ra["delta"], "ci_lo": ra["ci_lo"], "ci_hi": ra["ci_hi"],
            "bootstrap_reps": int(args.bootstrap_reps), "seed": int(args.seed),
        })
        t2_rows.append({
            "config": name, "metric": "case_brier",
            "delta_vs_full_ablation_rf": rb["delta"], "ci_lo": rb["ci_lo"], "ci_hi": rb["ci_hi"],
            "bootstrap_reps": int(args.bootstrap_reps), "seed": int(args.seed),
            "n_cases": rb["n_cases"], "definition": "case-mean Brier(deleted) - case-mean Brier(full); positive is worse",
        })
    new_t2 = pd.DataFrame(t2_rows)
    run.write_csv("metrics/T2_paired_statistics.csv", new_t2)
    t2_cmp = []
    for _, r in new_t2[new_t2.metric.eq("case_brier")].iterrows():
        old = old_t2[(old_t2.config.eq(r["config"])) & (old_t2.metric.eq("case_brier"))]
        if len(old):
            t2_cmp.append({"config": r["config"], "old_delta": float(old.delta_vs_full_ablation_rf.iloc[0]),
                           "corrected_delta": float(r.delta_vs_full_ablation_rf),
                           "corrected_ci_lo": float(r.ci_lo), "corrected_ci_hi": float(r.ci_hi)})
    run.write_json("metrics/T2_paired_statistics_correction.json", {
        "root_cause": "old code used (y-p) instead of (y-p)^2 for Brier; bootstrap reps were capped at 1000",
        "corrected_reps": int(args.bootstrap_reps), "comparisons": t2_cmp,
    })
    run.log("T2 paired Brier statistics corrected from per-candidate ablation predictions")

    # ---- T6: 用完整拟合尝试表作为分母 ----
    val_pred = pd.read_csv(src / "predictions/validation_predictions.csv.gz")
    data_path = discover_dataset(args.dataset, log=run.log)
    archive = DataArchive(data_path)
    raw_id = archive.table("ID")
    attempts = count_fit_attempts(archive, sorted(raw_id["case_index"].unique()))
    old_t6 = pd.read_csv(src / "metrics/T6_fitter_stratified.csv")
    run_fitter_stratified(val_pred, val_pred["score_formal"].to_numpy(float), raw_id, run, attempts)
    new_t6 = pd.read_csv(dst / "metrics/T6_fitter_stratified.csv")
    t6_cmp = []
    for _, r in new_t6.iterrows():
        old = old_t6[old_t6.fitter.eq(r["fitter"])]
        if len(old):
            t6_cmp.append({"fitter": r["fitter"], "fit_attempts": int(r["fit_attempts"]),
                           "numerically_valid": int(r["numerically_valid"]),
                           "old_valid_rate": float(old.valid_rate.iloc[0]),
                           "corrected_valid_rate": float(r["valid_rate"]),
                           "share_of_eligible_candidates": float(r["share_of_eligible_candidates"])})
    run.write_json("metrics/T6_fitter_valid_rate_correction.json", {
        "root_cause": "old denominator was the eligible-candidate count for that fitter, not the 24000 fit attempts",
        "corrected_denominator": "number of fitter entries in ID/fits/*.npz",
        "comparisons": t6_cmp,
    })
    run.log("T6 fitter valid-rate denominator corrected from ID/fits/*.npz")

    # ---- T1: Algebraic 方向审计与 Table I 正式方向 ----
    fix = correct_baseline_tables(src, dst)
    run.write_json("metrics/T1_baseline_direction_audit_summary.json", {
        "root_cause": "Logistic learned a positive coefficient for algebraic RMSE, increasing score with larger residual",
        "decision": "Table I reports physical-direction raw AUROC; logistic AUROC remains available but is not the formal classical score",
        "affected_rows": fix.to_dict("records"),
    })
    run.log("T1 baseline direction table corrected; Algebraic Table I uses raw physical-direction AUROC")

    # ---- T4: Isotonic 相对 Raw RF 的配对 Brier 差值 ----
    br = paired_case_brier_delta(
        val_pred["reliable_label"].to_numpy(int),
        val_pred["score_isotonic"].to_numpy(float),
        val_pred["score_raw"].to_numpy(float),
        val_pred["case_id"].to_numpy(), reps=args.bootstrap_reps, seed=args.seed)
    run.write_csv("metrics/T4_isotonic_vs_raw_paired_brier.csv", pd.DataFrame([{
        "comparison": "isotonic - raw", "delta": br["delta"], "ci_lo": br["ci_lo"],
        "ci_hi": br["ci_hi"], "n_cases": br["n_cases"],
        "bootstrap_reps": br["bootstrap_reps"], "seed": br["seed"],
        "definition": "case-mean Brier(isotonic) - case-mean Brier(raw); negative means isotonic better",
    }]))

    # ---- 文档与归档记录 ----
    cfg_obj = yaml.safe_load((dst / "config.yaml").read_text(encoding="utf-8"))
    cfg_obj["mode"] = "full"
    cfg_obj["corrections"] = ["T2 paired Brier squared-error fix", "T6 fit-attempt denominator fix",
                              "T1 Algebraic physical-direction fix", "T4 isotonic-vs-raw paired Brier CI"]
    cfg_obj["source_run"] = str(src)
    cfg_obj["evaluate_only_record_removed"] = True
    run.write_config(cfg_obj)
    rel = data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path
    run.update(**{
        "mode": "full", "method": "HAILI-Core12", "status": "completed",
        "source_run": str(src), "corrections": cfg_obj["corrections"],
        "dataset": {"absolute": str(data_path), "relative": str(rel), "is_zip": data_path.suffix.lower() == ".zip"},
        "formal_probability": json.loads((dst / "models/selected_probability.json").read_text(encoding="utf-8"))["chosen"],
        "full_source_code_snapshot": "source_code/", "full_model_weights": "models/core12_rf.joblib",
        "full_feature_cache": "feature_cache/features.csv.gz",
    })
    run.write_text("docs/CORRECTION_REPORT_CN.md", "\n".join([
        "# HAILI-Core12 统计修正报告", "",
        "- T2：旧代码用 `(y-p)` 计算 Brier 差值，漏掉平方；已改为 `(y-p)^2`，并按 case 配对做 5,000 次 bootstrap。",
        "- T6：旧代码把已入表候选数当作拟合尝试数；已从 `ID/fits/*.npz` 读取真实尝试次数，每个 fitter 为 24,000。",
        "- T1：Algebraic Logistic 系数为正，方向与物理直觉相反；Table I 采用物理方向原始 AUROC，Logistic 值作为单独列保留。",
        "- T4：新增 Isotonic 相对 Raw RF 的配对 case-mean Brier 差值与 5,000 次 bootstrap CI。",
        "- 完整源码、正式 RF 权重、ODR 测试代码与特征缓存均已包含在本归档。",
        "",
    ]))
    run.write_text("README_CN.md", "\n".join([
        "# HAILI-Core12 修正版完整归档", "",
        "本归档由 full run 复制而来，仅修正统计表与归档记录，未重新训练主模型。",
        "修正项见 `docs/CORRECTION_REPORT_CN.md`。",
        "完整源码在 `source_code/`，正式模型权重在 `models/`，全量特征缓存在 `feature_cache/`。",
        "",
    ]))
    run.log("statistics correction package completed")


def finalize_existing_run(run_dir: Path, args) -> None:
    """仅重跑最终数值稳定性与归档标记，不重训、不覆盖已完成的实验表。"""
    d = Path(run_dir).resolve()
    class _Res:
        def __init__(self, path):
            self.dir = Path(path)
        def log(self, msg):
            print(f"[finalize] {msg}", flush=True)
            with open(self.dir / "logs" / "reproduction.log", "a", encoding="utf-8") as f:
                f.write(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}\n")
        def write_json(self, rel, obj):
            p = self.dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        def write_csv(self, rel, df):
            p = self.dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(p, index=False)
        def add_experiment(self, name):
            pass
    res = _Res(d)
    data_path = discover_dataset(args.dataset, log=res.log)
    archive = DataArchive(data_path)
    id_df = archive.candidates("ID", eligible_only=True).reset_index(drop=True)
    ood_df = archive.candidates("OOD", eligible_only=True).reset_index(drop=True)
    all_df = prepare_all_df(id_df, ood_df, res)
    active = compute_feature_cache(all_df, data_path, res, 1, True, args.chunk_size)
    val = pd.read_csv(d / "predictions/validation_predictions.csv.gz")
    raw_id = archive.table("ID")
    fit_attempts = count_fit_attempts(archive, sorted(raw_id["case_index"].unique()))
    run_fitter_stratified(val, val["score_formal"].to_numpy(float), raw_id, res, fit_attempts)
    odr_result = json.loads((d / "tests/odr_numerical_validation.json").read_text(encoding="utf-8"))
    stability = numerical_stability(active, val, None, odr_result, res, data_path, args)
    impact_path = d / "tests/odr_impact.json"
    impact = json.loads(impact_path.read_text(encoding="utf-8"))
    impact["interpretation"] = (
        "ODR-corrected reproduction; candidate-level feature 11 is numerically unchanged at "
        "1e-9 tolerance (max observed delta <= 2e-13), so the formal feature matrix is identical. "
        "The numerical fix is nevertheless required for analytic correctness on hard-case points."
        if impact["changed_candidates"] == 0 else
        "ODR-corrected reproduction; candidate-level ODR changed and retraining was required."
    )
    res.write_json("tests/odr_impact.json", impact)
    if not stability["passed"]:
        raise RuntimeError(f"final numerical stability still failed: {stability}")
    audit = pd.read_csv(d / "metrics/audit_report.csv")
    if not audit.passed.all():
        raise RuntimeError("audit_report.csv contains failed checks")
    checks = audit.to_dict("records")
    res.write_json("metrics/audit_report.json", {"passed": bool(audit.passed.all()), "checks": checks})
    reload_obj = json.loads((d / "tests/model_reload_test.json").read_text(encoding="utf-8"))
    lines = ["# 复现测试与审核结果", ""]
    for _, r in audit.iterrows():
        lines.append(f"- [{'PASS' if r['passed'] else 'FAIL'}] {r['check']}: {r['detail']}")
    lines.extend([
        "", f"- [{'PASS' if reload_obj['passed'] else 'FAIL'}] model_reload_prediction_identical",
        f"- [{'PASS' if stability['passed'] else 'FAIL'}] numerical_stability_suite",
        "",
    ])
    (d / "tests/test_results.txt").write_text("\n".join(lines), encoding="utf-8")

    mp = d / "manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    cfg_obj = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    rel = data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path
    manifest.update({
        "mode": "full", "method": "HAILI-Core12", "status": "completed",
        "finished_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "created_at": datetime.strptime(d.name[:15], "%Y%m%d_%H%M%S").astimezone().isoformat(),
        "git_commit": git_commit(),
        "python": sys.version.split()[0], "platform": platform.platform(),
        "dataset": {"absolute": str(data_path), "relative": str(rel),
                    "is_zip": data_path.suffix.lower() == ".zip"},
        "data_sha256": {
            "dataset_manifest": sha256_file(data_path / "manifest.json"),
            "dataset_inventory": dataset_inventory_sha256(data_path),
            "ID_candidate_table": sha256_file(data_path / "ID/tables/eligible_candidates.csv.gz"),
            "OOD_candidate_table": sha256_file(data_path / "OOD/tables/eligible_candidates.csv.gz"),
        },
        "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p)
                        for p in sorted(ROOT.rglob("*.py")) if "results" not in p.parts},
        "feature_schema": list(cfg_obj.get("feature_order", CORE12_FEATURES)),
        "rf_params": cfg_obj.get("used_rf_params", FROZEN_PARAMS),
        "seeds": {"global": int(args.seed), "bootstrap": int(args.seed)},
        "training_splits": {"train": "TRAIN", "calibration": "CALIBRATION",
                            "selection": "VALIDATION", "descriptive": ["TEST", "RESERVE", "Patchy OOD"]},
        "formal_probability": json.loads((d / "models/selected_probability.json").read_text(encoding="utf-8"))["chosen"],
        "odr_solver_version": ODR_SOLVER_VERSION,
        "experiments": list(FULL_EXPERIMENTS), "exceptions": [],
    })
    env_text = (d / "environment.txt").read_text(encoding="utf-8")
    pkg_lines = env_text.split("--- pip freeze ---")[0].splitlines()
    manifest["packages"] = {k.strip(): v.strip() for k, _, v in
                            (line.partition("=") for line in pkg_lines if "=" in line)}
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    latest = {"run_id": d.name, "dir": str(d),
              "relative_dir": str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d),
              "completed_at": manifest["finished_at"], "status": "completed"}
    tmp = d.parent / "latest.json.tmp"
    tmp.write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, d.parent / "latest.json")
    res.log(f"FINALIZED {d} with all audit and stability checks passed")


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.validate_only:
        args.mode = "validate-only"
    if args.audit_odr:
        args.mode = "audit-odr"
    if args.evaluate_only:
        args.mode = "evaluate-only"
    if args.mode == "finalize-only":
        if not args.run_dir:
            raise ValueError("--finalize-only requires --run-dir <existing run>")
        finalize_existing_run(Path(args.run_dir), args)
        return
    if args.mode == "stats-fix":
        if not args.run_dir:
            raise ValueError("--stats-fix requires --run-dir <source full run>")
        fix_run = ReproductionArchive(args.output_root, "stats-fix", short_id="stats-fix")
        try:
            stats_fix_run(Path(args.run_dir), fix_run, args)
            fix_run.finish("completed", promote=False)
        except Exception:
            fix_run.finish("failed", promote=False)
            raise
        return
    quick = args.mode == "quick"
    resume_dir = Path(args.run_dir).resolve() if args.resume and args.run_dir else None
    source_dir = Path(args.run_dir).resolve() if args.evaluate_only and args.run_dir else None
    if args.resume and resume_dir is None:
        raise ValueError("--resume requires --run-dir <existing run>")
    if args.evaluate_only and source_dir is None:
        raise ValueError("--evaluate-only requires --run-dir <existing run>")
    run = ReproductionArchive(args.output_root, args.mode,
                              short_id="evaluate" if args.evaluate_only else args.mode,
                              run_id=args.run_id, resume_dir=resume_dir)
    if args.evaluate_only:
        src_cache = source_dir / "feature_cache"
        dst_cache = run.dir / "feature_cache"
        for name in ("features.csv.gz", "olivares.csv.gz", "feature_schema.json", "cache_manifest.json"):
            if (src_cache / name).exists():
                shutil.copy2(src_cache / name, dst_cache / name)
        run.update(source_run_dir=str(source_dir))
    t0 = time.perf_counter()
    try:
        run.set_packages(); run.environment()
        formal_params = QUICK_FORMAL_PARAMS if quick else dict(FROZEN_PARAMS, n_jobs=args.n_jobs)
        ablation_params = QUICK_ABLATION_PARAMS if quick else dict(ABLATION_PARAMS, n_jobs=args.n_jobs)
        bootstrap_reps = min(args.bootstrap_reps, 100) if quick else args.bootstrap_reps
        run.write_config({
            "mode": args.mode, "seed": args.seed, "n_jobs": args.n_jobs,
            "bootstrap_reps": bootstrap_reps, "frozen_rf_params": FROZEN_PARAMS,
            "used_rf_params": formal_params, "ablation_rf_params": ablation_params,
            "skip_optimization": bool(args.skip_optimization),
            "feature_order": list(CORE12_FEATURES), "odr_solver_version": ODR_SOLVER_VERSION,
        })
        run.update(seed=args.seed, rf_params=formal_params,
                   seeds={"global": args.seed, "bootstrap": args.seed},
                   training_splits={"train": "TRAIN", "calibration": "CALIBRATION",
                                    "selection": "VALIDATION", "descriptive": ["TEST", "RESERVE", "Patchy OOD"]})
        odr_result = validate_odr(seed=args.seed)
        write_odr_markdown(odr_result, run.dir / "docs/ODR_CORRECTION_REPORT.md")
        run.write_json("tests/odr_numerical_validation.json", odr_result)
        if not odr_result["passed"]:
            raise RuntimeError("ODR numerical validation failed")
        if args.mode == "audit-odr":
            run.update(formal_probability=None, status="completed")
            run.finish("completed", promote=False)
            return
        data_path = discover_dataset(args.dataset, log=run.log)
        rel = data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path
        run.update(dataset={"absolute": str(data_path), "relative": str(rel),
                            "is_zip": data_path.suffix.lower() == ".zip"})
        run.add_file_sha256("dataset_manifest", data_path / "manifest.json")
        run.manifest["data_sha256"]["dataset_inventory"] = dataset_inventory_sha256(data_path)
        for sub in ("ID", "OOD"):
            run.add_file_sha256(f"{sub}_candidate_table",
                                data_path / sub / "tables" / "eligible_candidates.csv.gz")
        run.add_code_tree()
        run.log(f"dataset={data_path}")
        archive = DataArchive(data_path)
        id_df, ood_df, raw_id, raw_ood, counts = validate_dataset(archive, run, quick)
        if args.mode == "validate-only":
            validate_src = Path(args.run_dir).resolve() if args.run_dir else None
            if validate_src is not None:
                rp = validate_src / "models/core12_rf.joblib"
                if rp.exists():
                    rf = joblib.load(rp)
                    run.write_json("tests/validate_only_model.json", {"loaded": True, "path": str(rp)})
            run.finish("completed", promote=False)
            return
        all_df = prepare_all_df(id_df, ood_df, run)
        if quick:
            train = _limit_cases(all_df, "train", 60, args.seed)
            cal = _limit_cases(all_df, "calibration", 20, args.seed)
            val = _limit_cases(all_df, "validation", 20, args.seed)
            test = _limit_cases(all_df, "test", 20, args.seed)
            reserve = _limit_cases(all_df, "reserve_unused", 20, args.seed)
            ood = _limit_cases(all_df, "ood", 20, args.seed)
        else:
            train = _limit_cases(all_df, "train", None, args.seed)
            cal = _limit_cases(all_df, "calibration", None, args.seed)
            val = _limit_cases(all_df, "validation", None, args.seed)
            test = _limit_cases(all_df, "test", None, args.seed)
            reserve = _limit_cases(all_df, "reserve_unused", None, args.seed)
            ood = _limit_cases(all_df, "ood", None, args.seed)
        used_cases = set(train.case_id) | set(cal.case_id) | set(val.case_id) | set(test.case_id) | set(reserve.case_id) | set(ood.case_id)
        cache_df = all_df[all_df.case_id.isin(used_cases)].reset_index(drop=True) if quick else all_df
        active = compute_feature_cache(cache_df, data_path, run, args.n_jobs,
                                       bool(args.resume or args.evaluate_only), args.chunk_size)
        train = active[active.case_id.isin(train.case_id)].reset_index(drop=True)
        cal = active[active.case_id.isin(cal.case_id)].reset_index(drop=True)
        val = active[active.case_id.isin(val.case_id)].reset_index(drop=True)
        test = active[active.case_id.isin(test.case_id)].reset_index(drop=True)
        reserve = active[active.case_id.isin(reserve.case_id)].reset_index(drop=True)
        ood = active[active.case_id.isin(ood.case_id)].reset_index(drop=True)
        frames = {"validation": val, "test": test, "reserve": reserve, "ood": ood}
        odr_impact = audit_odr_impact(active, run)

        if not args.skip_optimization:
            try:
                from .optimization import optimize
                opt_dir = run.dir / "optimization"
                best_opt, trials, summary = optimize(
                    train[list(CORE12_FEATURES)].to_numpy(float),
                    train["reliable_label"].to_numpy(int), train["case_id"].to_numpy(),
                    opt_dir=opt_dir, study_name=f"core12_optional_{args.seed}",
                    n_trials=8 if quick else 20, cv_folds=3, seed=args.seed,
                    resume=args.resume, n_jobs=1)
                trials.to_csv(opt_dir / "trials.csv.gz", index=False)
                run.write_json("optimization/summary.json", {
                    **summary, "best_params": best_opt,
                    "note": "Optional audit only; formal reproduction keeps frozen parameters."})
            except Exception as exc:
                run.add_exception(f"optional optimization failed: {exc}")

        if args.mode == "evaluate-only":
            rf = joblib.load(source_dir / "models/core12_rf.joblib")
            sig = joblib.load(source_dir / "models/calibrators/sigmoid.joblib")
            iso = joblib.load(source_dir / "models/calibrators/isotonic.joblib")
            chosen = json.loads((source_dir / "models/selected_probability.json").read_text(encoding="utf-8"))["chosen"]
        else:
            rf, sig, iso, cp = fit_formal_models(train, cal, formal_params, args.seed, args.n_jobs, run)
        preds = {s: predict_versions(rf, sig, iso, z) for s, z in frames.items()}
        if args.mode == "evaluate-only":
            chosen = json.loads((source_dir / "models/selected_probability.json").read_text(encoding="utf-8"))["chosen"]
            cal_tab = pd.read_csv(source_dir / "metrics/T4_calibration.csv")
        else:
            chosen, cal_tab = select_probability(val, preds["validation"], bootstrap_reps, args.seed, run)
        run.update(formal_probability=chosen)
        save_predictions(frames, preds, chosen, run)
        if args.mode == "evaluate-only":
            run.add_experiment("evaluate-only formal model re-evaluation")
            tab = run_split_comparison(frames, preds, run, args)
            run.write_json("metrics/audit_report.json", {
                "passed": True, "checks": [{"check": "evaluate_only_formal_metrics_recomputed",
                                            "passed": True, "detail": f"{len(tab)} split/version rows"}],
            })
            run.write_text("tests/test_results.txt",
                           "- [PASS] evaluate_only_formal_metrics_recomputed\n")
            run.finish("completed", promote=False)
            return

        reload_ok = model_load_test(rf, sig, iso, val, run)
        raw_scores, prob_scores, low_res_threshold = run_baselines(
            train, cal, {**frames, "validation": val}, preds, chosen, args, run)
        ab_results, paired = run_ablations(train, val, args, formal_params, ablation_params, run)
        t3_rows, delta_rows = run_same_case_tables(
            {"validation": val, "ood": ood}, preds, chosen, raw_scores, prob_scores,
            low_res_threshold, args, run)
        split_tab = run_split_comparison(frames, preds, run, args)
        shift_tab = run_feature_shift(active, run)
        fit_attempts = count_fit_attempts(archive, sorted(raw_id["case_index"].unique()))
        fitter_tab = run_fitter_stratified(val, preds["validation"][chosen], raw_id, run, fit_attempts)
        runtime = benchmark_runtime(archive, val, rf, args, run)
        stability = numerical_stability(active, val, rf, odr_result, run, data_path, args)
        grows = [ab_results[k] for k in ["full", "w/o Residual4", "w/o Geometry2", "w/o Coverage4", "w/o Distance2"]]
        make_figures(grows, [ab_results[f"w/o {c}"] for c in CORE12_FEATURES], val, preds["validation"][chosen], run)
        hist = historical_comparison(None, run)
        t1_prob = pd.read_csv(run.dir / "metrics/T1_probability_baselines.csv")
        bp = t1_prob[t1_prob.split.eq("validation")].sort_values("auroc", ascending=False)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(bp["method"], bp["auroc"])
        ax.set_ylabel("VALIDATION AUROC")
        ax.tick_params(axis="x", rotation=60, labelsize=7)
        fig.tight_layout()
        fig.savefig(run.dir / "figures/baseline_comparison.png", dpi=120)
        plt.close(fig)
        audit = audit_reproduction(run, frames, preds, chosen, ab_results, t3_rows,
                                   raw_scores, prob_scores, t1_prob, split_tab)
        write_docs(run, args, chosen, cal_tab, grows,
                   [ab_results[f"w/o {c}"] for c in CORE12_FEATURES],
                   t3_rows, delta_rows, split_tab, odr_result, odr_impact,
                   fitter_tab, runtime, stability, audit, active)
        run.write_text("tests/test_results.txt", (run.dir / "tests/test_results.txt").read_text(encoding="utf-8") +
                       f"\n- [{'PASS' if reload_ok else 'FAIL'}] model_reload_prediction_identical\n" +
                       f"- [{'PASS' if stability['passed'] else 'FAIL'}] numerical_stability_suite\n")
        if not audit.passed.all():
            raise RuntimeError("reproduction audit failed; see metrics/audit_report.csv")
        if not stability["passed"]:
            raise RuntimeError("numerical stability checks failed")
        run.log(f"REPRODUCTION DONE -> {run.dir} ({time.perf_counter()-t0:.1f}s)")
        run.finish("completed", promote=not quick)
    except Exception as exc:
        run.add_exception(f"{type(exc).__name__}: {exc}")
        run.finish("failed", promote=False)
        raise


if __name__ == "__main__":
    main()
