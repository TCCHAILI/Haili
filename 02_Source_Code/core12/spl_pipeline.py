"""HAILI-Core12 IEEE SPL submission pipeline (T0-T7).

Run from HAILI12:
    python -m core12.spl_pipeline --mode full --n-jobs 8
    python -m core12.spl_pipeline --mode quick --n-jobs 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, IsotonicRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as cfg
from .archive import RunArchive
from .data import DataArchive
from .evaluation import (case_bootstrap_ci, case_mean_brier, ece,
                         metrics, paired_case_bootstrap_auc_delta,
                         pairwise_winrate, reliability_curve)
from .features import CORE12_FEATURES, attach_all, columns, feature_matrix
from .olivares import olivares_indicators


FROZEN_PARAMS = {
    "max_depth": 16,
    "bootstrap": False,
    "n_estimators": 750,
    "min_samples_split": 8,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": 20261126,
    "n_jobs": 8,
}
ABLATION_PARAMS = {
    "max_depth": 16,
    "bootstrap": False,
    "n_estimators": 200,
    "min_samples_split": 8,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": 20261126,
    "n_jobs": 8,
}
BASE_DIR = Path(__file__).resolve().parents[1] / "results" / "HAILI_Core12_SPL"


def build_parser():
    p = argparse.ArgumentParser(prog="core12.spl_pipeline")
    p.add_argument("--dataset", default=None)
    p.add_argument("--mode", choices=("quick", "full"), default="full")
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--bootstrap-reps", type=int, default=200)
    return p


def _rf(params: dict) -> Pipeline:
    p = dict(params)
    p["n_jobs"] = int(p.get("n_jobs", 8))
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestClassifier(**p)),
    ])


def _calibrator(base, X, y, kind="sigmoid"):
    if kind == "sigmoid":
        try:
            from sklearn.frozen import FrozenEstimator
            return CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid").fit(X, y)
        except ImportError:
            return CalibratedClassifierCV(base, method="sigmoid", cv="prefit").fit(X, y)
    raise ValueError(kind)


def _p(model, X):
    return np.clip(model.predict_proba(X)[:, 1], 0, 1)


def _olivares_table(archive, subset, df, log):
    rows = []
    pairs = df[["case_id", "case_index"]].drop_duplicates("case_id")
    for i, (cid, idx) in enumerate(pairs.itertuples(index=False, name=None)):
        ind = olivares_indicators(archive.case_x(subset, int(idx)))
        rows.append({"case_id": cid, **{f"olivares_{k}": v for k, v in ind.items()}})
        if log and (i + 1) % 2000 == 0:
            log(f"  Olivares {subset}: {i+1}/{len(pairs)}")
    return pd.DataFrame(rows)


def _select_ids(df, split, limit, seed):
    ids = np.sort(df.loc[df.split.eq(split), "case_id"].unique())
    if limit is not None and limit < len(ids):
        ids = np.random.default_rng(seed).choice(ids, size=limit, replace=False)
    return ids


def _write_protocol(run: RunArchive, args, counts, data_path):
    protocol = {
        "version": "HAILI-Core12-SPL-v1",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "method": "HAILI-Core12",
        "feature_vector": "Phi_HAILI = [Phi_R4, Phi_G2, Phi_C4, Phi_D2] in R^12",
        "feature_order": list(CORE12_FEATURES),
        "model": "RandomForestClassifier",
        "hyperparameters": FROZEN_PARAMS,
        "primary_metric": "case_mean_brier",
        "secondary_metrics": ["auroc", "auprc", "log_loss", "ece", "same_case_win_rate"],
        "calibration_candidates": ["raw_rf", "sigmoid", "isotonic"],
        "calibration_selection": "VALIDATION case-mean Brier; lower is better",
        "difficulty_subsets": {
            "sampson_close": "max(S_s+,S_s-)/min(S_s+,S_s-) <= 1.10",
            "algebraic_close": "max(A+,A-)/min(A+,A-) <= 1.10",
            "hard_normal_looking": "unreliable candidate with res_rmse <= validation median of reliable candidates",
        },
        "data_policy": {
            "TRAIN_CALIBRATION_VALIDATION": "development only",
            "TEST_RESERVE_PATCHY": "historical exploratory comparison, not blind confirmation",
            "Fresh-ID_Fresh-Patchy_Fresh-Unseen": "required for final confirmation; availability checked separately",
        },
        "label_policy": "reliable_label unchanged; three original geometric error thresholds",
        "case_counts": counts,
        "dataset": str(data_path),
        "seed": args.seed,
    }
    run.write_json("docs/experiment_protocol.json", protocol)
    (run.dir / "docs/experiment_protocol.md").write_text(
        "# HAILI-Core12 Experiment Protocol\n\n"
        f"- Feature vector: `{', '.join(CORE12_FEATURES)}`\n"
        "- Model: RandomForestClassifier; frozen hyperparameters in `experiment_protocol.json`.\n"
        "- Primary metric: VALIDATION case-mean Brier.\n"
        "- CALIBRATION used only for probability calibration.\n"
        "- TEST/RESERVE/Patchy are historical exploratory comparisons, not blind confirmation.\n"
        "- Fresh data required for final confirmation; never used for tuning.\n",
        encoding="utf-8")


def main(argv=None):
    args = build_parser().parse_args(argv)
    quick = args.mode == "quick"
    t0 = time.perf_counter()
    run = RunArchive(BASE_DIR, short_id="spl")
    run.set_packages()
    for sub in ("docs", "figures", "predictions", "tests", "models/calibrators"):
        (run.dir / sub).mkdir(parents=True, exist_ok=True)
    run.add_code_tree(Path(__file__).resolve().parents[1])
    run.update(seed=args.seed, mode=args.mode, method="HAILI-Core12",
               features=list(CORE12_FEATURES), params=FROZEN_PARAMS)

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from paths import resolve_dataset
    data_path = resolve_dataset(args.dataset)
    archive = DataArchive(data_path)
    run.add_sha256("dataset_manifest", data_path / "manifest.json")
    run.log(f"dataset={data_path}")

    id_all = archive.candidates("ID")
    ood_all = archive.candidates("OOD")
    DataArchive.check_case_groups(id_all)
    DataArchive.check_case_groups(ood_all)

    lim = None if not quick else 80
    cal_lim = None if not quick else 20
    counts = {}
    splits = {}
    for s in ("train", "calibration", "validation", "test", "reserve_unused"):
        ids = _select_ids(id_all, s, lim if s == "train" else cal_lim, args.seed)
        counts[s] = len(ids)
        splits[s] = id_all[id_all.case_id.isin(ids)].reset_index(drop=True)
    ids = _select_ids(ood_all, "ood", 30 if quick else None, args.seed)
    counts["ood"] = len(ids)
    splits["ood"] = ood_all[ood_all.case_id.isin(ids)].reset_index(drop=True)
    run.write_json("splits/case_counts.json", counts)
    pd.DataFrame([{"split": s, "case_id": c} for s, cs in splits.items() for c in cs]) \
        .to_csv(run.dir / "splits/selected_case_ids.csv", index=False)

    _write_protocol(run, args, counts, data_path)

    run.log("attaching Core12 features")
    for s, subset in (("train", "ID"), ("calibration", "ID"), ("validation", "ID"),
                      ("test", "ID"), ("reserve_unused", "ID"), ("ood", "OOD")):
        splits[s] = attach_all(archive, subset, splits[s], run.log)

    run.log("computing Olivares A-D")
    for s, subset in (("train", "ID"), ("calibration", "ID"), ("validation", "ID"),
                      ("test", "ID"), ("reserve_unused", "ID"), ("ood", "OOD")):
        ol = _olivares_table(archive, subset, splits[s], run.log)
        splits[s] = splits[s].merge(ol, on="case_id", how="left")

    train, cal, val = (splits["train"], splits["calibration"], splits["validation"])
    test, reserve, ood = (splits["test"], splits["reserve_unused"], splits["ood"])

    # ---- T0/T4: final RF and calibration variants
    params = dict(FROZEN_PARAMS)
    params["n_jobs"] = args.n_jobs
    Xtr = feature_matrix(train, "core12")
    ytr = train[cfg.LABEL_COLUMN].to_numpy(int)
    rf = _rf(params).fit(Xtr, ytr)
    Xcal = feature_matrix(cal, "core12")
    ycal = cal[cfg.LABEL_COLUMN].to_numpy(int)
    sig = _calibrator(rf, Xcal, ycal, "sigmoid")
    joblib.dump(rf, run.dir / "models/core12_rf.joblib")
    joblib.dump(sig, run.dir / "models/calibrators/sigmoid.joblib")

    evals = {"validation": val, "test": test, "reserve": reserve, "ood": ood}
    preds = {}
    for name, frame in evals.items():
        X = feature_matrix(frame, "core12")
        preds[name] = {"raw": _p(rf, X), "sigmoid": _p(sig, X)}
        cols = {"case_id": frame.case_id.to_numpy(), cfg.LABEL_COLUMN: frame[cfg.LABEL_COLUMN].to_numpy(int),
                "score_raw": preds[name]["raw"], "score_sigmoid": preds[name]["sigmoid"]}
        pd.DataFrame(cols).to_csv(run.dir / f"predictions/{name}_predictions.csv.gz", index=False)

    cal_rows = []
    for name in ("raw", "sigmoid"):
        m = metrics(val[cfg.LABEL_COLUMN], preds["validation"][name], val.case_id)
        cal_rows.append({"method": name, **m})
    # Isotonic (optional): fit on CALIBRATION with raw RF scores as input
    iso = IsotonicRegression(out_of_bounds="clip").fit(_p(rf, Xcal), ycal)
    joblib.dump(iso, run.dir / "models/calibrators/isotonic.joblib")
    iso_val = np.clip(iso.predict(preds["validation"]["raw"]), 0, 1)
    preds["validation"]["isotonic"] = iso_val
    cal_rows.append({"method": "isotonic", **metrics(val[cfg.LABEL_COLUMN], iso_val, val.case_id)})
    pd.DataFrame(cal_rows).to_csv(run.dir / "metrics/calibration_metrics.csv", index=False)
    chosen = min(cal_rows, key=lambda r: r["brier"])["method"]
    run.write_json("metrics/frozen_probability.json", {
        "chosen": chosen,
        "reason": "lowest VALIDATION case-mean Brier among raw/sigmoid/isotonic",
        "comparison": cal_rows,
    })
    rc = reliability_curve(val[cfg.LABEL_COLUMN], preds["validation"][chosen])
    rc.to_csv(run.dir / "metrics/reliability_curve.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 1], [0, 1], "k--", alpha=.5)
    ax.plot(rc.mean_pred, rc.empirical, "o-")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Empirical rate")
    ax.set_title(f"Core12 reliability ({chosen})")
    fig.tight_layout(); fig.savefig(run.dir / "figures/reliability_validation.png", dpi=120); plt.close(fig)

    # ---- T1: classical single-metric baselines (raw direction + logistic adapted)
    score_cols = {
        "Algebraic RMSE": "alg_rmse" if "alg_rmse" in train.columns else "res_rmse",
        "Sampson": "sampson_rmse" if "sampson_rmse" in train.columns else "res_rmse",
        "ODR RMSE": "odr_rmse",
        "Radial RMSE": "radial_rmse",
        "Median abs residual": "res_median_abs",
        "Olivares A": "olivares_A", "Olivares B": "olivares_B",
        "Olivares C": "olivares_C", "Olivares D": "olivares_D",
    }
    t1_rows = []
    for name, col in score_cols.items():
        if col not in train.columns:
            continue
        x = val[col].to_numpy(float)
        # physical direction: distances lower better; Olivares direction chosen on TRAIN only
        if name.startswith("Olivares"):
            auc_p = roc_auc_score(train[cfg.LABEL_COLUMN], train[col].to_numpy(float))
            direction = 1.0 if auc_p >= .5 else -1.0
            score = direction * x
        else:
            score = -x
        m = metrics(val[cfg.LABEL_COLUMN], (score - np.nanmin(score)) /
                    max(np.nanmax(score) - np.nanmin(score), 1e-12), val.case_id)
        t1_rows.append({"method": name, "mode": "raw", "direction": -1 if name.startswith("Olivares") is False else 1,
                        **m})
        # adapted logistic probability
        lr = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                       ("scale", StandardScaler()),
                       ("lr", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                 random_state=args.seed))])
        lr.fit(train[[col]].to_numpy(float), ytr)
        p = _p(lr, val[[col]].to_numpy(float))
        t1_rows.append({"method": name, "mode": "logistic_adapted", "direction": "learned",
                        **metrics(val[cfg.LABEL_COLUMN], p, val.case_id)})
    hm = metrics(val[cfg.LABEL_COLUMN], preds["validation"][chosen], val.case_id)
    t1_rows.append({"method": "HAILI-Core12", "mode": "formal", "direction": "probability", **hm})
    pd.DataFrame(t1_rows).to_csv(run.dir / "metrics/T1_baseline_metrics.csv", index=False)

    # ---- T2: 4 group ablations + 12 LOO, fixed RF config
    group_sets = {
        "full": list(CORE12_FEATURES),
        "w/o Residual4": [c for c in CORE12_FEATURES if c not in cfg.RESIDUAL4],
        "w/o Geometry2": [c for c in CORE12_FEATURES if c not in cfg.GEOMETRY2],
        "w/o Coverage4": [c for c in CORE12_FEATURES if c not in cfg.COVERAGE4],
        "w/o Distance2": [c for c in CORE12_FEATURES if c not in cfg.CORE12_EXTRA],
    }
    ab_params = dict(ABLATION_PARAMS); ab_params["n_jobs"] = args.n_jobs
    yval = val[cfg.LABEL_COLUMN].to_numpy(int)
    gval = val.case_id.to_numpy()
    full_p = None
    t2g = []
    for name, cols in group_sets.items():
        m = _rf(ab_params).fit(train[cols].to_numpy(float), ytr)
        p = _p(m, val[cols].to_numpy(float))
        if name == "full":
            full_p = p
        mm = metrics(yval, p, gval)
        mm["config"] = name; mm["n_features"] = len(cols)
        t2g.append(mm)
    pd.DataFrame(t2g).to_csv(run.dir / "metrics/T2_group_ablation.csv", index=False)

    t2l = []
    for drop in CORE12_FEATURES:
        cols = [c for c in CORE12_FEATURES if c != drop]
        m = _rf(ab_params).fit(train[cols].to_numpy(float), ytr)
        p = _p(m, val[cols].to_numpy(float))
        mm = metrics(yval, p, gval)
        mm["dropped_feature"] = drop
        mm["auroc_delta_vs_full"] = mm["auroc"] - metrics(yval, full_p, gval)["auroc"]
        t2l.append(mm)
    pd.DataFrame(t2l).to_csv(run.dir / "metrics/T2_leave_one_feature_out.csv", index=False)
    val[list(CORE12_FEATURES)].corr().to_csv(run.dir / "metrics/T2_feature_correlation.csv")

    # ---- T3: same-case difficulty subsets
    chosen_pred = preds["validation"][chosen]
    t3_rows = []
    for kind in ("all", "sampson_close", "residual_matched", "hard_normal_looking"):
        r = pairwise_winrate(yval, chosen_pred, gval, val, kind,
                             reps=args.bootstrap_reps, seed=args.seed)
        r["subset"] = kind; r["method"] = "HAILI-Core12"
        t3_rows.append(r)
        for bname, bp in (("Sampson", -val["sampson_rmse"].to_numpy(float) if "sampson_rmse" in val else None),
                          ("ODR", -val["odr_rmse"].to_numpy(float))):
            if bp is None:
                continue
            rb = pairwise_winrate(yval, bp, gval, val, kind,
                                  reps=args.bootstrap_reps, seed=args.seed)
            rb["subset"] = kind; rb["method"] = bname
            t3_rows.append(rb)
    pd.DataFrame(t3_rows).to_csv(run.dir / "metrics/T3_same_case.csv", index=False)

    # paired stats vs baselines on validation
    prow = []
    for name, p in (("HAILI-Core12", chosen_pred), ("Sampson", -val["sampson_rmse"].to_numpy(float))):
        r = paired_case_bootstrap_auc_delta(yval, chosen_pred if name == "HAILI-Core12" else p,
                                            chosen_pred if name != "HAILI-Core12" else -val["sampson_rmse"].to_numpy(float),
                                            gval, reps=args.bootstrap_reps, seed=args.seed)
        r["comparison"] = name
        prow.append(r)
    pd.DataFrame(prow).to_csv(run.dir / "metrics/T3_paired_stats.csv", index=False)

    # ---- T5 status: fresh data not available inside this package
    fresh_status = {
        "Fresh-ID": "not_generated", "Fresh-Patchy": "not_generated",
        "Fresh-Unseen-OOD": "not_generated",
        "reason": "No data generator exists inside HAILI12; historical TEST/RESERVE/Patchy were inspected previously and cannot serve as blind confirmation.",
        "command_if_generator_available": (
            "Use external v12 archive_engine.py with new seeds, then run core12.spl_pipeline "
            "on the generated bundle without changing the frozen protocol."
        ),
    }
    run.write_json("metrics/T5_fresh_status.json", fresh_status)

    # ---- T6: fitter stratification and runtime
    frows = []
    for fitter, z in val.groupby("fitter"):
        idx = z.index.to_numpy()
        p = chosen_pred[idx]
        mm = metrics(z[cfg.LABEL_COLUMN].to_numpy(int), p, z.case_id.to_numpy())
        mm["fitter"] = fitter
        mm["n_eligible"] = len(z)
        frows.append(mm)
    pd.DataFrame(frows).to_csv(run.dir / "metrics/T6_fitter_stratified.csv", index=False)

    sample = val.iloc[0]
    Xdemo = archive.case_x("ID", int(sample.case_index))
    with archive._open_binary(f"ID/fits/{int(sample.case_index):06d}.npz") as f:
        with np.load(f, allow_pickle=True) as zl:
            fitters = np.array(zl["fitters"], copy=True)
            centers = np.array(zl["center"], copy=True)
            Qs = np.array(zl["Q"], copy=True)
    j = int(np.flatnonzero(fitters == sample.fitter)[0])
    t0c = time.perf_counter()
    for _ in range(20):
        from .features import compute_row
        compute_row(Xdemo, centers[j], Qs[j])
    feat_ms = (time.perf_counter() - t0c) * 1000 / 20
    t0i = time.perf_counter()
    for _ in range(20):
        _p(rf, feature_matrix(val.iloc[:256], "core12"))
    infer_ms = (time.perf_counter() - t0i) * 1000 / 20 / 256
    run.write_json("metrics/T6_runtime.json", {
        "hardware": __import__("platform").platform(), "cpu_count": os.cpu_count(),
        "feature_ms_per_candidate": feat_ms,
        "rf_inference_ms_per_candidate": infer_ms,
        "end_to_end_ms_per_candidate": feat_ms + infer_ms,
    })

    # ---- T7: paper materials and summary
    (run.dir / "docs/PAPER_METHOD.md").write_text(
        "# HAILI-Core12 Method\n\n"
        "HAILI-Core12 estimates candidate-specific reliability from a 12-dimensional feature vector: "
        "four residual statistics, two candidate-geometry statistics, four direction-coverage "
        "statistics, and two point-to-surface distance features (ODR and radial). A random forest "
        "learns the mapping from these features to a reliability probability. ODR and radial "
        "distances are classical geometric quantities, normalized by a robust radial scale. "
        "The method is post-fit candidate assessment, not a new ellipsoid fitter.\n",
        encoding="utf-8")
    summary = {
        "run_id": run.run_id,
        "chosen_probability": chosen,
        "validation_metrics": metrics(yval, chosen_pred, gval),
        "freeze": "Core12 feature set and RF hyperparameters frozen before evaluation",
        "fresh_confirmation": "not completed",
        "outputs": "models, predictions, T1-T6 tables, protocol, paper method",
    }
    run.write_json("docs/FINAL_SUMMARY.json", summary)

    run.finish("completed")
    run.log(f"SPL PIPELINE DONE -> {run.dir} (elapsed {(time.perf_counter()-t0)/60:.1f} min)")


if __name__ == "__main__":
    main()
