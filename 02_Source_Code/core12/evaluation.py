"""IEEE SPL 实验体系 T2--T6：公平对照、同 case 配对、LOFO、OOD、敏感性。

所有模型必须在同一有效候选集、同一真实标签上评价；
Olivares 同 case 同分按 0.5 胜率计；Bootstrap 以 case 为重采样单位。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (BASELINE_FEATURES, CORE10_FEATURES, LABEL_COLUMN,
                     OLIVARES_COLUMNS)
from .features import compute_core10_from_fit, rotate_random
from .olivares import (OlivaresFLS, fit_olivares_supervised,
                       predict_olivares_supervised, predict_single)


# ---------------------------------------------------------------- 基础指标
def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, int); p = np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            out += m.sum() / len(p) * abs(np.mean(y[m]) - np.mean(p[m]))
    return float(out)


def reliability_curve(y, p, n_bins=10):
    y = np.asarray(y, int); p = np.asarray(p, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append({"bin": b, "count": int(m.sum()),
                     "mean_pred": float(np.mean(p[m])) if m.any() else np.nan,
                     "empirical": float(np.mean(y[m])) if m.any() else np.nan})
    return pd.DataFrame(rows)


def metrics(y, p, groups=None) -> dict:
    y = np.asarray(y, int); p = np.asarray(p, float)
    out = {"n": int(len(y)), "positive_rate": float(np.mean(y)) if len(y) else np.nan}
    if not len(y):
        return out
    has_two = np.unique(y).size == 2
    out.update({
        "auroc": float(roc_auc_score(y, p)) if has_two else np.nan,
        "auprc": float(average_precision_score(y, p)) if has_two else np.nan,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-9, 1 - 1e-9))) if has_two else np.nan,
        "ece": ece(y, p),
    })
    if groups is not None:
        out["case_brier"] = case_mean_brier(y, p, groups)
    return out


def case_mean_brier(y, p, groups):
    codes = pd.factorize(groups, sort=False)[0]
    err = (np.asarray(y, float) - np.asarray(p, float)) ** 2
    return float(np.mean(np.bincount(codes, weights=err) / np.maximum(np.bincount(codes), 1)))


def case_bootstrap_ci(y, p, groups, reps=200, seed=0, statistic="auroc"):
    """case 级重采样；Olivares 同 case 同分自然落在同一重采样单元内。"""
    y = np.asarray(y, int); p = np.asarray(p, float); g = np.asarray(groups)
    ids = np.unique(g)
    if len(ids) < 2:
        return (np.nan, np.nan, 0)
    by = {k: np.flatnonzero(g == k) for k in ids}
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(reps):
        ix = np.concatenate([by[k] for k in rng.choice(ids, size=len(ids), replace=True)])
        if np.unique(y[ix]).size < 2:
            continue
        if statistic == "auroc":
            scores.append(roc_auc_score(y[ix], p[ix]))
        elif statistic == "brier":
            scores.append(brier_score_loss(y[ix], p[ix]))
    if len(scores) < 10:
        return (np.nan, np.nan, len(scores))
    return tuple(np.quantile(scores, [0.025, 0.975]).tolist()) + (len(scores),)


def paired_case_bootstrap_auc_delta(y, p_a, p_b, groups, reps=200, seed=0) -> dict:
    """配对 case bootstrap：AUROC(a) - AUROC(b) 的差值及 95% CI。"""
    y = np.asarray(y, int); a = np.asarray(p_a, float)
    b = np.asarray(p_b, float); g = np.asarray(groups)
    ids = np.unique(g)
    if len(ids) < 2 or len(y) != len(a) or len(y) != len(b):
        return {"delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n_boot": 0}
    by = {k: np.flatnonzero(g == k) for k in ids}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        ix = np.concatenate([by[k] for k in rng.choice(ids, size=len(ids), replace=True)])
        if np.unique(y[ix]).size < 2:
            continue
        diffs.append(roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix]))
    if len(diffs) < 10:
        return {"delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n_boot": len(diffs)}
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"delta": float(np.mean(diffs)), "ci_lo": float(lo),
            "ci_hi": float(hi), "n_boot": len(diffs)}


def paired_case_bootstrap_winrate_delta(y, p_a, p_b, groups, df, kind="all",
                                        reps=200, seed=0) -> dict:
    """配对 case bootstrap：同 case 胜率(a) - 胜率(b)，同分按 0.5，按 case 重采样。"""
    y = np.asarray(y, int); a = np.asarray(p_a, float)
    b = np.asarray(p_b, float); g = np.asarray(groups)
    per_a, per_b = [], []
    for cid in np.unique(g):
        idx = np.flatnonzero(g == cid)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        mask = _pair_mask(kind, df, pos, neg)
        if not mask.any():
            continue
        da = a[pos][:, None] - a[neg][None, :]
        db = b[pos][:, None] - b[neg][None, :]
        sa = np.where(da > 0, 1.0, np.where(da < 0, 0.0, 0.5))
        sb = np.where(db > 0, 1.0, np.where(db < 0, 0.0, 0.5))
        per_a.append(float(sa[mask].mean()))
        per_b.append(float(sb[mask].mean()))
    if len(per_a) < 2:
        return {"delta": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "n_cases": len(per_a)}
    aa, bb = np.asarray(per_a), np.asarray(per_b)
    diff = aa - bb
    rng = np.random.default_rng(seed)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(reps)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"delta": float(diff.mean()), "ci_lo": float(lo),
            "ci_hi": float(hi), "n_cases": len(diff)}


def save_predictions(out_dir, split_name, df, predictions) -> None:
    """保存逐候选预测，便于独立复算配对统计。"""
    d = Path(out_dir) / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    keep = [c for c in ("case_id", "case_index", "split", "fitter", LABEL_COLUMN,
                        "res_rmse", "sampson_rmse") if c in df.columns]
    out = df[keep].reset_index(drop=True).copy()
    for name, p in predictions.items():
        out[f"score_{name}"] = np.asarray(p)
    out.to_csv(d / f"{split_name}_candidate_predictions.csv.gz", index=False)


# ---------------------------------------------------------------- 模型装配
def attach_olivares(df: pd.DataFrame, oliv: pd.DataFrame) -> pd.DataFrame:
    return df.merge(oliv[["case_id", *OLIVARES_COLUMNS]], on="case_id", how="left")


def _rf_pipeline(params: dict, seed: int, n_jobs: int) -> Pipeline:
    p = {k: v for k, v in params.items() if k not in {"random_state", "n_jobs", "max_samples"}
         or k == "max_samples"}
    p["random_state"] = seed
    p["n_jobs"] = n_jobs
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestClassifier(**p)),
    ])


def fit_baselines(train_df, cal_df, best_params, seed=0, n_jobs=1,
                  thresholds=None, fls_epochs=60):
    """所有基线只在 TRAIN 训练；阈值/校准只在 CALIBRATION/开发集确定。"""
    models = {}
    # 残差与 Sampson 的传统校准基线：必须标准化，否则量纲差异会导致方向/系数异常。
    # 标准化后 LogisticRegression 自动学习正确负系数，不做人工翻转（避免翻转准则过拟合）。
    for name, feat in (("Sampson+Logistic", "sampson_rmse"),
                       ("Algebraic+Cal", "res_rmse")):
        m = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=seed)),
        ])
        m.fit(train_df[[feat]].to_numpy(float), train_df[LABEL_COLUMN].to_numpy(int))
        p_train = np.clip(m.predict_proba(train_df[[feat]].to_numpy(float))[:, 1], 0, 1)
        train_auc = float(roc_auc_score(train_df[LABEL_COLUMN].to_numpy(int), p_train))
        kind = "single_flipped" if train_auc < 0.5 else "single"
        models[name] = (kind, m, feat)
        if name == "Algebraic+Cal":
            models["_algebraic_direction"] = {
                "train_auc_before_flip": train_auc,
                "flipped": kind == "single_flipped",
                "note": "TRAIN 上 res_rmse 与标签正相关；按 TRAIN AUROC 数据驱动翻转，方向在 TRAIN 确定",
            }
    # 新增传统几何距离的单指标 Logistic 基线（与上面同容量）
    traditional_single = (
        ("ODR+Logistic", "odr_rmse"),
        ("Radial+Logistic", "radial_rmse"),
        ("Taubin+Logistic", "taubin_rmse_raw"),
        ("Robust-Median+Logistic", "robust_median"),
    )
    for name, feat in traditional_single:
        if feat not in train_df.columns or train_df[feat].notna().sum() < 50:
            continue
        m = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("logit", LogisticRegression(max_iter=2000, class_weight="balanced",
                                         random_state=seed)),
        ])
        x = train_df[[feat]].to_numpy(float)
        m.fit(x, train_df[LABEL_COLUMN].to_numpy(int))
        # 方向自检：该单指标在 TRAIN 上可能与标签正相关（大残差 case 覆盖更全），
        # 导致 Logistic 系数为负方向；以 TRAIN AUROC 为准决定是否翻转，并记录。
        p_train = np.clip(m.predict_proba(x)[:, 1], 0, 1)
        train_auc = float(roc_auc_score(train_df[LABEL_COLUMN].to_numpy(int), p_train))
        models[name] = ("single_flipped" if train_auc < 0.5 else "single", m, feat)
    # 同容量 RF 基线：特征组不同，参数用正式寻优结果，避免容量混淆
    geom2 = ("center_offset_ratio", "axis_ratio_fit")
    rf_groups = [
        ("Residual4", BASELINE_FEATURES["residual4"]),
        ("Coverage4", BASELINE_FEATURES["coverage4"]),
        ("Residual+Coverage8", BASELINE_FEATURES["residual_coverage8"]),
        ("DataOnly7", BASELINE_FEATURES["data_only7"]),
        ("Olivares4+RF", OLIVARES_COLUMNS),
    ]
    # 8D -> 10D 消融：Residual+Coverage8 + Geometry2 = HAILI-Core10
    rf_groups.append(("Res+Cov8+Geom2", BASELINE_FEATURES["residual_coverage8"] + geom2))
    # 传统几何距离组合（无 HAILI 方向覆盖特征）
    if all(c in train_df.columns for c in ("odr_rmse", "radial_rmse")):
        rf_groups.append(("TraditionalDistances4", ("odr_rmse", "radial_rmse",
                                                     "taubin_rmse_raw", "robust_median")))
    for name, feats in rf_groups:
        X = train_df[list(feats)].to_numpy(float)
        y = train_df[LABEL_COLUMN].to_numpy(int)
        w = train_df["case_weight"].to_numpy(float) if "case_weight" in train_df else None
        base = _rf_pipeline(best_params, seed, n_jobs)
        if w is None:
            base.fit(X, y)
        else:
            base.fit(X, y, rf__sample_weight=w)
        try:
            from sklearn.frozen import FrozenEstimator
            cal = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
        except ImportError:
            cal = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
        cal.fit(cal_df[list(feats)].to_numpy(float), cal_df[LABEL_COLUMN].to_numpy(int))
        models[name] = ("features", cal, list(feats))
    # Olivares4 + Logistic（case 等权）
    lr = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
    ])
    w = train_df["case_weight"].to_numpy(float) if "case_weight" in train_df else np.ones(len(train_df))
    lr.fit(train_df[list(OLIVARES_COLUMNS)].to_numpy(float),
           train_df[LABEL_COLUMN].to_numpy(int), clf__sample_weight=w)
    models["Olivares4+Logistic"] = ("oliv", lr, None)
    # O2: 零阶 TSK（case 级训练）
    case_dev = (train_df.groupby("case_id", as_index=False)
                .agg({**{c: "first" for c in OLIVARES_COLUMNS},
                      LABEL_COLUMN: "mean"}))
    fls = OlivaresFLS(epochs=fls_epochs, seed=seed).fit(case_dev)
    models["Olivares-C+D-FLS"] = ("fls", fls, None)
    models["_thresholds"] = thresholds
    return models


def predict_all(models, haili_model, df: pd.DataFrame) -> dict:
    """在完全相同的候选集合上产生所有方法的分数。"""
    out = {}
    y = df[LABEL_COLUMN].to_numpy(int)
    out["HAILI-Core10"] = np.clip(
        haili_model.predict_proba(df[list(CORE10_FEATURES)])[:, 1], 0.0, 1.0)
    for name, value in models.items():
        if name.startswith("_"):
            continue
        kind, model, feats = value
        if kind in ("single", "single_flipped", "features"):
            x = df[[feats]].to_numpy(float) if isinstance(feats, str) else df[list(feats)].to_numpy(float)
            p = np.clip(model.predict_proba(x)[:, 1], 0.0, 1.0)
            out[name] = 1.0 - p if kind == "single_flipped" else p
        elif kind == "oliv":
            out[name] = predict_olivares_supervised(model, df)
        elif kind == "fls":
            case_p = model.predict_proba(df[["case_id", *OLIVARES_COLUMNS]])
            out[name] = case_p
    th = models.get("_thresholds")
    if th:
        raw = predict_single(df, th)
        for i, col in enumerate(OLIVARES_COLUMNS):
            v = df[col].to_numpy(float) * th[col]["direction"]
            lo, hi = np.nanmin(v), np.nanmax(v)
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                v = (v - lo) / (hi - lo)
            else:
                v = np.full_like(v, 0.5)
            out[f"Olivares-{col[-1]}"] = np.clip(v, 0.0, 1.0)
            out[f"Olivares-{col[-1]}-hard"] = raw[i]
    return out


# ---------------------------------------------------------------- T2
def run_t2(splits: dict, predictions: dict, out_dir, reps=200, seed=0) -> pd.DataFrame:
    rows = []
    for split_name, (y, g) in splits.items():
        for name, scores in predictions[split_name].items():
            m = metrics(y, scores, g)
            lo, hi, nboot = case_bootstrap_ci(y, scores, g, reps=reps, seed=seed)
            rows.append({"split": split_name, "method": name, **m,
                         "auroc_ci_lo": lo, "auroc_ci_hi": hi,
                         "bootstrap_reps": nboot})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "T2_overall_metrics.csv"), index=False)
    # Core10 对最强残差基线与强传统基线的配对 AUROC 差值及 95% CI
    delta_rows = []
    for split_name, (y, g) in splits.items():
        pa = predictions[split_name].get("HAILI-Core10")
        for base in ("Residual+Coverage8", "Sampson+Logistic"):
            pb = predictions[split_name].get(base)
            if pa is None or pb is None:
                continue
            r = paired_case_bootstrap_auc_delta(y, pa, pb, g, reps=reps, seed=seed)
            delta_rows.append({"split": split_name,
                               "comparison": f"HAILI-Core10 - {base}", **r})
    pd.DataFrame(delta_rows).to_csv(os.path.join(out_dir, "T2_paired_auc_delta.csv"), index=False)
    # 可靠性图
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plotted = [s for s in ("validation", "test", "reserve") if s in predictions][:2]
    for ax, split_name in zip(axes, plotted):
        if split_name not in predictions:
            continue
        y, _ = splits[split_name]
        p = predictions[split_name].get("HAILI-Core10")
        if p is None:
            continue
        rc = reliability_curve(y, p)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.plot(rc["mean_pred"], rc["empirical"], "o-")
        ax.set_title(f"Reliability ({split_name})")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Empirical rate")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "T2_reliability.png"), dpi=120)
    plt.close(fig)
    return tab


# ---------------------------------------------------------------- T3
def _pair_mask(kind: str, df: pd.DataFrame, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """返回 (n_pos, n_neg) 布尔掩码，默认全 True。"""
    full = np.ones((len(pos), len(neg)), bool)
    if kind == "all":
        return full
    rp = df["res_rmse"].to_numpy(float)[pos]
    rn = df["res_rmse"].to_numpy(float)[neg]
    sp = df["sampson_rmse"].to_numpy(float)[pos]
    sn = df["sampson_rmse"].to_numpy(float)[neg]
    if kind == "residual_matched":
        scale = np.maximum(np.abs(rp[:, None]), np.abs(rn[None, :])) + 1e-12
        return np.abs(rp[:, None] - rn[None, :]) / scale <= 0.10
    if kind == "sampson_close":
        scale = np.maximum(np.abs(sp[:, None]), np.abs(sn[None, :])) + 1e-12
        return np.abs(sp[:, None] - sn[None, :]) / scale <= 0.10
    if kind == "hard_normal_looking":
        # 不可靠候选却具有较低残差：几何外观正常但真值恢复错误
        thr = np.nanmedian(np.concatenate([rp, rn]))
        return np.broadcast_to((rn <= thr)[None, :], full.shape).copy()
    raise ValueError(kind)


def pairwise_winrate(y, p, groups, df, kind="all", reps=200, seed=0):
    """同 case 可靠优于不可靠的胜率；完全同分按 0.5 计。"""
    y = np.asarray(y, int); p = np.asarray(p, float); g = np.asarray(groups)
    per_case, case_ids, n_pairs = [], [], []
    for cid in np.unique(g):
        idx = np.flatnonzero(g == cid)
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        mask = _pair_mask(kind, df, pos, neg)
        if not mask.any():
            continue
        diff = p[pos][:, None] - p[neg][None, :]
        s = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
        per_case.append(float(s[mask].mean()))
        case_ids.append(cid)
        n_pairs.append(int(mask.sum()))
    if len(per_case) < 2:
        return {"win_rate": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                "n_cases": len(per_case), "n_pairs": int(np.sum(n_pairs))}
    rng = np.random.default_rng(seed)
    arr = np.asarray(per_case)
    boots = [arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(reps)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"win_rate": float(arr.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_cases": len(arr), "n_pairs": int(np.sum(n_pairs))}


def run_t3(df, predictions, out_dir, reps=200, seed=0,
           split_name="validation") -> pd.DataFrame:
    y = df[LABEL_COLUMN].to_numpy(int)
    g = df["case_id"].to_numpy()
    rows = []
    for kind in ("all", "residual_matched", "sampson_close", "hard_normal_looking"):
        for name, p in predictions.items():
            if name.endswith("-hard"):
                continue
            r = pairwise_winrate(y, p, g, df, kind=kind, reps=reps, seed=seed)
            rows.append({"subset": kind, "method": name, **r})
    tab = pd.DataFrame(rows)
    tab.insert(0, "split", split_name)
    tab.to_csv(os.path.join(out_dir, f"T3_same_case_pairs_{split_name}.csv"), index=False)

    # HAILI 对 Sampson / Residual+Coverage8 的配对胜率差值（case bootstrap）
    pa = predictions.get("HAILI-Core10")
    drows = []
    if pa is not None:
        for kind in ("all", "residual_matched", "sampson_close", "hard_normal_looking"):
            for base in ("Sampson+Logistic", "Residual+Coverage8", "Algebraic+Cal"):
                pb = predictions.get(base)
                if pb is None:
                    continue
                r = paired_case_bootstrap_winrate_delta(y, pa, pb, g, df, kind,
                                                        reps=reps, seed=seed)
                drows.append({"split": split_name, "subset": kind,
                              "comparison": f"HAILI-Core10 - {base}", **r})
    pd.DataFrame(drows).to_csv(
        os.path.join(out_dir, f"T3_paired_winrate_delta_{split_name}.csv"), index=False)
    return tab


# ---------------------------------------------------------------- T4
def run_t4(train_df, cal_df, val_df, best_params, predictions,
           out_dir, seed=0, n_jobs=1, lofo=True,
           fitter_rates=None, haili_scores=None) -> tuple:
    val_df = val_df.reset_index(drop=True)
    if haili_scores is None:
        haili_scores = predictions.get("HAILI-Core10")
    haili_scores = np.asarray(haili_scores, float)
    rows = []
    for fitter, z in val_df.groupby("fitter"):
        y = z[LABEL_COLUMN].to_numpy(int)
        p = (haili_scores[z.index.to_numpy()]
             if len(haili_scores) == len(val_df) else np.full(len(z), np.nan))
        auroc = float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan
        rows.append({
            "fitter": fitter,
            "n_candidates": len(z),
            "eligible_fraction": (fitter_rates or {}).get(fitter, np.nan),
            "positive_rate": float(np.mean(y)),
            "haili_auroc": auroc,
        })
    strat = pd.DataFrame(rows)
    strat.to_csv(os.path.join(out_dir, "T4_fitter_stratified.csv"), index=False)

    lofo_rows = []
    if lofo:
        from .training import fit_rf, fit_sigmoid_calibrator, predict_raw
        for fitter in sorted(val_df["fitter"].unique()):
            tr = train_df[train_df["fitter"] != fitter]
            cal = cal_df[cal_df["fitter"] != fitter]
            va = val_df[val_df["fitter"] == fitter]
            if len(tr) < 100 or len(cal) < 20 or va[LABEL_COLUMN].nunique() < 2:
                continue
            rf = fit_rf(tr, {**best_params, "random_state": seed, "n_jobs": n_jobs})
            cm = fit_sigmoid_calibrator(rf, cal)
            p = np.clip(cm.predict_proba(va[list(CORE10_FEATURES)])[:, 1], 0.0, 1.0)
            m = metrics(va[LABEL_COLUMN].to_numpy(int), p, va["case_id"].to_numpy())
            lofo_rows.append({"held_out_fitter": fitter, "n_train": len(tr),
                              "n_cal": len(cal), "n_val": len(va), **m})
    lofo_tab = pd.DataFrame(lofo_rows)
    lofo_tab.to_csv(os.path.join(out_dir, "T4_lofo.csv"), index=False)
    return strat, lofo_tab


# ---------------------------------------------------------------- T5
def run_t5(id_df, ood_df, id_predictions, ood_predictions, figures_dir,
           id_split_name="ID_test") -> pd.DataFrame:
    rows = []
    for name in id_predictions:
        if name not in ood_predictions:
            continue
        for split, df, preds in ((id_split_name, id_df, id_predictions),
                                 ("OOD_patchy", ood_df, ood_predictions)):
            m = metrics(df[LABEL_COLUMN].to_numpy(int), preds[name], df["case_id"].to_numpy())
            rows.append({"domain": split, "method": name, **m})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(os.path.dirname(figures_dir), "metrics", "T5_ood_metrics.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in id_predictions:
        if name in ood_predictions:
            for split, df, preds, style in (("ID", id_df, id_predictions, "-"),
                                            ("OOD", ood_df, ood_predictions, "--")):
                rc = reliability_curve(df[LABEL_COLUMN].to_numpy(int), preds[name])
                ax.plot(rc["mean_pred"], rc["empirical"], style,
                        label=f"{name} {split}", alpha=0.8)
    ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Empirical rate")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "T5_ood_reliability.png"), dpi=120)
    plt.close(fig)
    return tab


# ---------------------------------------------------------------- T6
def run_t6(archive, val_df, haili_model, params, seed=0, n_rotations=3):
    """标签阈值敏感性、旋转不变性、数值稳定性与推断耗时。"""
    from .features import core10_matrix
    out = {}
    y = val_df[LABEL_COLUMN].to_numpy(int)
    p = np.clip(haili_model.predict_proba(val_df[list(CORE10_FEATURES)])[:, 1], 0.0, 1.0)
    sens = []
    for thr in (0.5, 0.75, 1.0, 1.5, 2.0):
        yy = (val_df["failure_ratio"].to_numpy(float) <= thr).astype(int)
        if np.unique(yy).size == 2:
            sens.append({"failure_ratio_threshold": thr, "positive_rate": float(yy.mean()),
                         "auroc": float(roc_auc_score(yy, p)),
                         "brier": float(brier_score_loss(yy, p))})
    out["label_sensitivity"] = sens

    # 共同旋转不变性：从若干 case 的 npz 重算 Core10
    rng = np.random.default_rng(seed)
    sample_idx = val_df["case_index"].unique()[:12]
    if archive is not None and len(sample_idx):
        rows = []
        fitfile = f"ID/fits/{int(sample_idx[0]):06d}.npz"
        for idx in sample_idx:
            try:
                with archive._open_binary(f"ID/fits/{int(idx):06d}.npz") as f:
                    with np.load(f, allow_pickle=True) as z:
                        X = archive.case_x("ID", int(idx))
                        fitters = z["fitters"]
                        centers = z["center"]; Qs = z["Q"]
                        elig = z["rf_eligible"]
                        valid = np.flatnonzero(np.asarray(elig) == 1)
                        if not len(valid):
                            continue
                        j = int(valid[0])
                        base = compute_core10_from_fit(X, centers[j], Qs[j])
                        for r in range(n_rotations):
                            R = rotate_random(seed + r)
                            rot = compute_core10_from_fit(X @ R.T, centers[j] @ R.T,
                                                          R @ Qs[j] @ R.T)
                            rows.append({"case_index": int(idx), "fitter": str(fitters[j]),
                                         "rotation": r,
                                         "max_abs_diff": max(abs(base[k] - rot[k]) for k in base)})
            except Exception:
                continue
        out["rotation_invariance"] = rows

    t0 = time.perf_counter()
    for _ in range(20):
        haili_model.predict_proba(val_df[list(CORE10_FEATURES)].iloc[:512])
    dt = (time.perf_counter() - t0) / 20
    out["inference"] = {"seconds_per_512_candidates": dt,
                        "milliseconds_per_candidate": dt * 1000 / 512}
    return out


# ---------------------------------------------------------------- 深度诊断（本轮新增）
def feature_shift_diagnosis(id_df, ood_df, features=CORE10_FEATURES) -> pd.DataFrame:
    """ID/OOD 特征分布对比：分位数、KS 统计量、均值漂移（不用于调参，仅诊断）。"""
    from scipy.stats import ks_2samp
    rows = []
    for col in features:
        a = pd.to_numeric(id_df[col], errors="coerce").dropna().to_numpy(float)
        b = pd.to_numeric(ood_df[col], errors="coerce").dropna().to_numpy(float)
        if len(a) < 10 or len(b) < 10:
            continue
        ks = ks_2samp(a, b)
        rows.append({
            "feature": col,
            "id_median": float(np.median(a)), "ood_median": float(np.median(b)),
            "id_p05": float(np.quantile(a, 0.05)), "id_p95": float(np.quantile(a, 0.95)),
            "ood_p05": float(np.quantile(b, 0.05)), "ood_p95": float(np.quantile(b, 0.95)),
            "id_mean": float(np.mean(a)), "ood_mean": float(np.mean(b)),
            "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
            "median_shift_ratio": float(abs(np.median(b) - np.median(a)) /
                                        max(abs(np.median(a)), 1e-12)),
        })
    return pd.DataFrame(rows).sort_values("ks_statistic", ascending=False)


def calibration_comparison(id_df, ood_df, raw_predictions, cal_predictions,
                           out_dir, reps=200, seed=0) -> pd.DataFrame:
    """raw RF vs sigmoid：ID 与 OOD 上同时比较判别与概率指标。

    raw_predictions / cal_predictions 均为 dict: domain -> array，分别取对应 domain。
    """
    rows = []
    domains = (
        ("ID_reserve", id_df, raw_predictions["ID_reserve"], cal_predictions["ID_reserve"]),
        ("OOD_patchy", ood_df, raw_predictions["OOD_patchy"], cal_predictions["OOD_patchy"]),
    )
    for domain, df, raw_p, cal_p in domains:
        y = df[LABEL_COLUMN].to_numpy(int); g = df["case_id"].to_numpy()
        for kind, preds in (("raw_rf", raw_p), ("sigmoid", cal_p)):
            m = metrics(y, preds, g)
            lo, hi, _ = case_bootstrap_ci(y, preds, g, reps=reps, seed=seed)
            rows.append({"domain": domain, "probability": kind, **m,
                         "auroc_ci_lo": lo, "auroc_ci_hi": hi})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "T5_calibration_raw_vs_sigmoid.csv"), index=False)
    return tab


def ood_paired_t3(ood_df, predictions, out_dir, reps=200, seed=0) -> pd.DataFrame:
    """OOD 同 case 候选级配对（用户独立复算的 1055 case 指标纳入正式归档）。"""
    y = ood_df[LABEL_COLUMN].to_numpy(int)
    g = ood_df["case_id"].to_numpy()
    rows = []
    for kind in ("all", "residual_matched", "sampson_close", "hard_normal_looking"):
        for name, p in predictions.items():
            if name.endswith("-hard") or name.startswith("Olivares-"):
                continue
            r = pairwise_winrate(y, p, g, ood_df, kind=kind, reps=reps, seed=seed)
            rows.append({"subset": kind, "method": name, **r})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "T3_same_case_pairs_ood.csv"), index=False)
    a = predictions.get("HAILI-Core10"); b = predictions.get("Sampson+Logistic")
    drows = []
    if a is not None and b is not None:
        for kind in ("all", "residual_matched", "sampson_close", "hard_normal_looking"):
            r = paired_case_bootstrap_winrate_delta(y, a, b, g, ood_df, kind,
                                                    reps=reps, seed=seed)
            drows.append({"subset": kind, "comparison": "HAILI-Core10 - Sampson+Logistic", **r})
    pd.DataFrame(drows).to_csv(os.path.join(out_dir, "T3_paired_winrate_delta_ood.csv"), index=False)
    return tab


def ablation_8d_10d(splits_predictions, splits_frames, out_dir, reps=200, seed=0) -> pd.DataFrame:
    """8D(Residual+Coverage8) -> 10D(Core10) 在各 domain 的配对 AUROC 差值 + fitter 分层。"""
    rows = []
    for split, preds in splits_predictions.items():
        frame = splits_frames[split]
        a = preds.get("HAILI-Core10"); b = preds.get("Residual+Coverage8")
        if a is None or b is None:
            continue
        r = paired_case_bootstrap_auc_delta(frame[LABEL_COLUMN].to_numpy(int),
                                            a, b, frame["case_id"].to_numpy(),
                                            reps=reps, seed=seed)
        rows.append({"domain": split, "comparison": "Core10 - Residual+Coverage8", **r})
        for fitter, z in frame.groupby("fitter"):
            sub_a = a[z.index.to_numpy()]; sub_b = b[z.index.to_numpy()]
            if np.unique(z[LABEL_COLUMN]).size < 2:
                continue
            rf = paired_case_bootstrap_auc_delta(z[LABEL_COLUMN].to_numpy(int),
                                                 sub_a, sub_b, z["case_id"].to_numpy(),
                                                 reps=max(50, reps // 4), seed=seed)
            rows.append({"domain": split, "comparison": f"Core10 - Residual+Coverage8 [{fitter}]", **rf})
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(out_dir, "T7_ablation_8d_10d.csv"), index=False)
    return tab


def threshold_classification(frame, p, threshold=0.5) -> dict:
    """固定阈值下的分类表现：召回、精确率、预测均值、实际正例比例。"""
    y = np.asarray(frame[LABEL_COLUMN], int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {
        "threshold": threshold,
        "n": int(len(y)),
        "actual_positive_rate": float(np.mean(y)),
        "predicted_probability_mean": float(np.mean(p)),
        "predicted_positive_rate": float(np.mean(pred)),
        "recall": float(tp / max(tp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "true_positive": tp, "false_negative": fn, "false_positive": fp,
    }
