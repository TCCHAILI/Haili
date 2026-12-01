"""Optuna TPE 自动寻优：case 分组 CV、case 平均 Brier 主目标、SQLite 持久化与恢复。"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import GroupKFold

from .config import DEFAULT_SEARCH_SPACE, LABEL_COLUMN


def suggest_params(trial):
    """Initial search space, fixed before any TEST/OOD inspection."""
    max_depth = trial.suggest_categorical("max_depth", DEFAULT_SEARCH_SPACE["max_depth"])
    bootstrap = trial.suggest_categorical("bootstrap", DEFAULT_SEARCH_SPACE["bootstrap"])
    params = {
        "n_estimators": trial.suggest_int("n_estimators", *DEFAULT_SEARCH_SPACE["n_estimators"], step=50),
        "max_depth": max_depth,
        "min_samples_split": trial.suggest_int("min_samples_split", *DEFAULT_SEARCH_SPACE["min_samples_split"]),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", *DEFAULT_SEARCH_SPACE["min_samples_leaf"]),
        "max_features": trial.suggest_categorical("max_features", DEFAULT_SEARCH_SPACE["max_features"]),
        "bootstrap": bootstrap,
        "class_weight": trial.suggest_categorical("class_weight", DEFAULT_SEARCH_SPACE["class_weight"]),
    }
    if bootstrap:
        params["max_samples"] = trial.suggest_float("max_samples", *DEFAULT_SEARCH_SPACE["max_samples"])
    return params


def case_mean_brier(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> float:
    """每个 case 等权的 Brier Score（避免候选多的 case 主导）。"""
    codes = pd.factorize(groups, sort=False)[0]
    err = (np.asarray(y, float) - np.asarray(p, float)) ** 2
    s = np.bincount(codes, weights=err)
    n = np.bincount(codes)
    return float(np.mean(s / np.maximum(n, 1)))


def fold_metrics(y, p, groups) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    out = {
        "case_brier": case_mean_brier(y, p, groups),
        "brier": float(np.mean((y - p) ** 2)),
    }
    if np.unique(y).size == 2:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        out["log_loss"] = float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9)))
    else:
        out.update(auroc=np.nan, auprc=np.nan, log_loss=np.nan)
    return out


def make_objective(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   cv_folds: int, seed: int):
    def objective(trial):
        params = suggest_params(trial)
        params["random_state"] = seed
        params["n_jobs"] = 1
        records = []
        splitter = GroupKFold(n_splits=cv_folds)
        for tr, va in splitter.split(X, y, groups):
            model = RandomForestClassifier(**params)
            model.fit(X[tr], y[tr])
            p = model.predict_proba(X[va])[:, 1]
            records.append(fold_metrics(y[va], p, groups[va]))
        avg = {k: float(np.nanmean([r[k] for r in records])) for k in records[0]}
        for k, v in avg.items():
            trial.set_user_attr(k, v)
        return avg["case_brier"]
    return objective


def optimize(X: np.ndarray, y: np.ndarray, groups: np.ndarray, *,
             opt_dir, study_name: str, n_trials: int, cv_folds: int,
             seed: int, resume: bool = False, n_jobs: int = 1):
    """返回 (best_params, trials_df, summary)。无 Optuna 时随机搜索回退。"""
    os.makedirs(opt_dir, exist_ok=True)
    db = os.path.join(opt_dir, "optuna_study.db")
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        optuna = None

    if optuna is not None:
        storage = f"sqlite:///{db}"
        sampler = optuna.samplers.TPESampler(seed=seed)
        pruner = optuna.pruners.MedianPruner(n_warmup_steps=2)
        study = optuna.create_study(
            study_name=study_name, storage=storage, direction="minimize",
            sampler=sampler, pruner=pruner, load_if_exists=resume,
        )
        study.optimize(make_objective(X, y, groups, cv_folds, seed),
                       n_trials=n_trials, show_progress_bar=True,
                       catch=(Exception,), n_jobs=1)
        rows = []
        for t in study.trials:
            rows.append({
                "trial": t.number,
                "state": str(t.state).split(".")[-1],
                "value": t.value,
                **t.params,
                **{f"attr_{k}": v for k, v in t.user_attrs.items()},
            })
        trials = pd.DataFrame(rows)
        best = dict(study.best_params)
        best["random_state"] = seed
        best["n_jobs"] = n_jobs
        summary = {
            "backend": "optuna_tpe", "n_trials": len(study.trials),
            "best_value": float(study.best_value),
            "best_trial": int(study.best_trial.number),
            "search_space": DEFAULT_SEARCH_SPACE,
            "objective": "case_mean_brier", "cv": f"GroupKFold({cv_folds})",
        }
        return best, trials, summary

    # ---- sklearn 随机搜索回退：无 Optuna 时仍能完整运行 ----
    rng = np.random.default_rng(seed)
    rows = []
    best_v, best_p = np.inf, None
    for i in range(n_trials):
        p = {
            "n_estimators": int(rng.integers(200, 801)),
            "max_depth": None if rng.random() < 0.2 else int(rng.integers(10, 41)),
            "min_samples_split": int(rng.integers(2, 21)),
            "min_samples_leaf": int(rng.integers(1, 11)),
            "max_features": rng.choice(["sqrt", 0.5, 0.75, 1.0]),
            "bootstrap": bool(rng.random() < 0.5),
            "class_weight": rng.choice([None, "balanced", "balanced_subsample"]),
        }
        if p["bootstrap"]:
            p["max_samples"] = float(rng.uniform(0.5, 1.0))
        p["random_state"] = seed
        p["n_jobs"] = 1
        metrics = []
        for tr, va in GroupKFold(n_splits=cv_folds).split(X, y, groups):
            m = RandomForestClassifier(**p)
            m.fit(X[tr], y[tr])
            metrics.append(fold_metrics(y[va], m.predict_proba(X[va])[:, 1], groups[va]))
        v = float(np.mean([m["case_brier"] for m in metrics]))
        rows.append({"trial": i, "state": "COMPLETE", "value": v, **p,
                     **{f"attr_{k}": np.mean([m[k] for m in metrics]) for k in metrics[0]}})
        if v < best_v:
            best_v, best_p = v, dict(p)
        print(f"[random-search] trial {i + 1}/{n_trials} case_brier={v:.5f}", flush=True)
    best_p["n_jobs"] = n_jobs
    summary = {
        "backend": "sklearn_random_search", "n_trials": n_trials,
        "best_value": float(best_v), "best_trial": int(np.argmin([r["value"] for r in rows])),
        "search_space": DEFAULT_SEARCH_SPACE, "objective": "case_mean_brier",
        "cv": f"GroupKFold({cv_folds})",
        "note": "Optuna unavailable; reproducible random-search fallback.",
    }
    return best_p, pd.DataFrame(rows), summary
