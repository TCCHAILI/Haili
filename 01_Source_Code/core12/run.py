"""HAILI-Core12 training and evaluation CLI."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as c10, evaluation as ev, optimization as opt
from .archive import RunArchive
from .data import DataArchive
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from . import config as fcfg
from .features import columns, feature_matrix, attach_all
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import resolve_dataset


def build_parser():
    p = argparse.ArgumentParser(prog="core12")
    p.add_argument("--dataset", default=None,
                   help="v12 dataset path; auto-discovered if omitted")
    p.add_argument("--model", choices=("core10", "core12", "core14", "td4d", "all"), default="all")
    p.add_argument("--mode", choices=("quick", "develop"), default="develop")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n-trials", type=int, default=60)
    p.add_argument("--cv-folds", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--search-cases", type=int, default=2000)
    p.add_argument("--bootstrap-reps", type=int, default=200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--evaluate", default=None, help="evaluate an existing run dir")
    return p


def _metrics(y, p, g):
    return ev.metrics(y, p, g)


def _build_rf(params: dict) -> Pipeline:
    p = {k: v for k, v in params.items() if k not in ("random_state", "n_jobs")}
    p["random_state"] = int(params.get("random_state", 0))
    p["n_jobs"] = int(params.get("n_jobs", 1))
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestClassifier(**p)),
    ])


def _fit_rf_matrix(X, y, params):
    return _build_rf(params).fit(X, y)


def _fit_calibrator(rf, X, y):
    try:
        from sklearn.frozen import FrozenEstimator
        return CalibratedClassifierCV(FrozenEstimator(rf), method="sigmoid").fit(X, y)
    except ImportError:
        return CalibratedClassifierCV(rf, method="sigmoid", cv="prefit").fit(X, y)


def _predict(model, X):
    return np.clip(model.predict_proba(X)[:, 1], 0, 1)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.evaluate:
        from .evaluate import evaluate_run
        evaluate_run(args.evaluate, args.dataset)
        return
    quick = args.quick or args.mode == "quick"
    if quick:
        args.n_trials = min(args.n_trials, 4)
        args.search_cases = min(args.search_cases, 60)
        args.bootstrap_reps = min(args.bootstrap_reps, 40)

    dataset_path = resolve_dataset(args.dataset)
    run = RunArchive(fcfg.RUN_ROOT, short_id="ff")
    run.set_packages()
    for sub in ("predictions", "docs", "figures"):
        (run.dir / sub).mkdir(parents=True, exist_ok=True)
    models = (("core10", "core12", "core14", "td4d") if args.model == "all" else (args.model,))
    run.update(seed=args.seed, dataset=str(dataset_path), quick=quick,
               models=list(models), n_trials=args.n_trials,
               search_cases=args.search_cases, primary_metric="case_brier")
    cfg = vars(args).copy()
    cfg["dataset"] = str(dataset_path) if args.dataset is None else str(args.dataset)
    cfg["feature_schemas"] = {m: columns(m) for m in models}
    cfg["search_space"] = c10.DEFAULT_SEARCH_SPACE
    run.write_config(cfg)

    archive = DataArchive(dataset_path)
    id_all = archive.candidates("ID"); ood_all = archive.candidates("OOD")
    case_ids = {}
    for s in ("train", "calibration", "validation", "test", "reserve_unused"):
        ids = np.sort(id_all.loc[id_all.split.eq(s), "case_id"].unique())
        if quick:
            lim = {"train": 60, "calibration": 20, "validation": 20,
                   "test": 20, "reserve_unused": 20}[s]
            ids = np.random.default_rng(args.seed).choice(ids, size=min(lim, len(ids)), replace=False)
        case_ids[s] = ids
    ids = np.sort(ood_all.case_id.unique())
    if quick:
        ids = np.random.default_rng(args.seed).choice(ids, size=min(30, len(ids)), replace=False)
    case_ids["ood"] = ids
    pd.DataFrame([{"split": s, "case_id": c} for s, cs in case_ids.items() for c in cs]) \
        .to_csv(run.dir / "splits/selected_case_ids.csv", index=False)

    frames = {}
    for s, cs in case_ids.items():
        src = ood_all if s == "ood" else id_all
        frames[s] = src[src.case_id.isin(cs)].copy()
    run.log("attaching unified Core10/Core12/Core14 features")
    for s, subset in (("train", "ID"), ("calibration", "ID"), ("validation", "ID"),
                      ("test", "ID"), ("reserve_unused", "ID"), ("ood", "OOD")):
        frames[s] = attach_all(archive, subset, frames[s], run.log)
    train = frames["train"].reset_index(drop=True)
    cal = frames["calibration"].reset_index(drop=True)
    val = frames["validation"].reset_index(drop=True)

    search_ids = np.random.default_rng(args.seed).choice(
        train.case_id.unique(), size=min(args.search_cases, train.case_id.nunique()),
        replace=False)
    search = train[train.case_id.isin(search_ids)].reset_index(drop=True)
    results = []
    all_preds = {}
    for m in models:
        run.log(f"[{m}] Optuna search: {args.n_trials} trials, {len(search)} candidates")
        X = feature_matrix(search, m)
        y = search[c10.LABEL_COLUMN].to_numpy(int)
        g = search.case_id.to_numpy()
        best, trials, summ = opt.optimize(
            X, y, g, opt_dir=run.dir / "optimization",
            study_name=f"ff_{m}_{run.run_id}",
            n_trials=args.n_trials, cv_folds=args.cv_folds, seed=args.seed,
            resume=args.resume, n_jobs=args.n_jobs)
        trials.insert(0, "model", m)
        trials.to_csv(run.dir / "optimization" / f"{m}_trials.csv", index=False)
        run.write_json(f"optimization/{m}_best_params.json", best)
        X_train = feature_matrix(train, m)
        y_train = train[c10.LABEL_COLUMN].to_numpy(int)
        rf = _fit_rf_matrix(X_train, y_train, best)
        calib = _fit_calibrator(rf, feature_matrix(cal, m),
                                cal[c10.LABEL_COLUMN].to_numpy(int))
        md = run.dir / "models" / m
        md.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf, md / "rf.joblib")
        joblib.dump({"calibrated": calib, "features": columns(m), "params": best},
                    md / "calibrated.joblib")

        preds = {}
        for split, frame in (("validation", val), ("test", frames["test"]),
                             ("reserve", frames["reserve_unused"]), ("ood", frames["ood"])):
            f = frame.reset_index(drop=True)
            Xf = feature_matrix(f, m)
            raw = _predict(rf, Xf)
            cal_p = _predict(calib, Xf)
            preds[split] = {"raw": raw, "calibrated": cal_p}
            yv = f[c10.LABEL_COLUMN].to_numpy(int); gv = f.case_id.to_numpy()
            for kind, p in preds[split].items():
                results.append({"model": m, "split": split, "probability": kind,
                                **_metrics(yv, p, gv)})
        all_preds[m] = preds

    pd.DataFrame(results).to_csv(run.dir / "metrics/validation_comparison.csv", index=False)
    frame_by_split = {"validation": val, "test": frames["test"],
                      "reserve": frames["reserve_unused"], "ood": frames["ood"]}
    for m, preds in all_preds.items():
        for split, kinds in preds.items():
            f = frame_by_split[split].reset_index(drop=True)
            out = pd.DataFrame({"case_id": f.case_id, c10.LABEL_COLUMN: f[c10.LABEL_COLUMN],
                                **{f"score_{m}_{k}": v for k, v in kinds.items()}})
            out.to_csv(run.dir / f"predictions/{split}_{m}.csv.gz", index=False)

    run.finish("completed")
    run.log(f"FEATUREFUSION DONE -> {run.dir}")


if __name__ == "__main__":
    main()
