"""Olivares et al. (Sensors 2013, DOI 10.3390/s130911797) 输入有效性基线。

原论文四项指标（第 3.1 节公式 9-12）严格按定义实现；
所有指标只使用原始观测点云 X，绝不接触候选 Q/c、真值或 fitter。

适配记录（与原文磁力计场景不同，必须明示）：
  * 球坐标原点取点云质心（原文为传感器原点）；θ=仰角[-90,90]，φ=方位角[-180,180]。
  * 直方图：θ 18 bin、φ 36 bin（原文未给定 bin 数，此处固定并记录）。
  * 凸包：先对重复点去重；Qhull 退化/异常时指标 D=0。
  * O2 为零阶 TSK 框架的适配版：原论文输出标定误差，此处输出候选可靠概率，
    因此标记为 Olivares-inspired adapted baseline，不宣称逐项复现。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .config import OLIVARES_COLUMNS


def spherical_indicators(X: np.ndarray, theta_bins: int = 18,
                         phi_bins: int = 36) -> dict:
    """计算 Olivares A/B（球坐标 IQR 和 / 空 bin 数和）。"""
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 4 or not np.isfinite(X).all():
        raise ValueError("Olivares indicators require finite N x 3, N>=4")
    Z = X - X.mean(axis=0)
    radii = np.linalg.norm(Z, axis=1)
    good = radii > 1e-12
    Z = Z[good]
    radii = radii[good]
    if len(Z) < 4:
        return {"A": 0.0, "B": float(theta_bins + phi_bins)}
    elevation = np.degrees(np.arcsin(np.clip(Z[:, 2] / radii, -1, 1)))
    azimuth = np.degrees(np.arctan2(Z[:, 1], Z[:, 0]))
    q1t, q3t = np.quantile(elevation, [0.25, 0.75])
    q1p, q3p = np.quantile(azimuth, [0.25, 0.75])
    A = float((q3t - q1t) + (q3p - q1p))
    ht, _ = np.histogram(elevation, bins=theta_bins, range=(-90.0, 90.0))
    hp, _ = np.histogram(azimuth, bins=phi_bins, range=(-180.0, 180.0))
    B = float(np.count_nonzero(ht == 0) + np.count_nonzero(hp == 0))
    return {"A": A, "B": B}


def cartesian_indicators(X: np.ndarray) -> dict:
    """计算 Olivares C/D（轴程和 / 凸包体积）。"""
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 4 or not np.isfinite(X).all():
        raise ValueError("Olivares indicators require finite N x 3, N>=4")
    C = float(np.sum(np.ptp(X, axis=0)))
    pts = np.unique(X, axis=0)
    D = 0.0
    if len(pts) >= 4:
        try:
            hull = ConvexHull(pts)
            D = float(max(hull.volume, 0.0))
        except (QhullError, ValueError, np.linalg.LinAlgError):
            D = 0.0
    return {"C": C, "D": D}


def olivares_indicators(X: np.ndarray) -> dict:
    """返回 {'A','B','C','D'}；仅依赖 X。"""
    out = spherical_indicators(X)
    out.update(cartesian_indicators(X))
    return out


def indicators_frame(rows) -> "object":
    """rows: iterable of (case_id, case_index, dict) -> DataFrame。"""
    import pandas as pd
    data = []
    for cid, idx, ind in rows:
        data.append({
            "case_id": cid,
            "case_index": int(idx),
            "olivares_A": ind["A"],
            "olivares_B": ind["B"],
            "olivares_C": ind["C"],
            "olivares_D": ind["D"],
        })
    return pd.DataFrame(data)


def _scan_threshold(x: np.ndarray, y: np.ndarray, direction: float):
    """给定方向下扫描分位阈值，最大化 Youden J；返回 (threshold, J)。"""
    x = np.asarray(x, float)
    finite = np.isfinite(x)
    if finite.sum() < 2 or np.unique(y[finite]).size < 2:
        return float(np.nanmedian(x)), 0.0
    cand = np.unique(np.quantile(x[finite], np.linspace(0.02, 0.98, 61)))
    p = int(np.sum(y == 1)); n = int(np.sum(y == 0))
    best_j, best_t = -1.0, float(np.median(x[finite]))
    for t in cand:
        pred = ((direction * x) >= (direction * t)).astype(int)
        tp = int(np.sum((pred == 1) & (y == 1)))
        tn = int(np.sum((pred == 0) & (y == 0)))
        if p and n:
            j = tp / p + tn / n - 1.0
            if j > best_j:
                best_j, best_t = float(j), float(t)
    return best_t, best_j


def fit_single_thresholds(dev_df, label_column: str = "reliable_label") -> dict:
    """O1 阈值法：方向与阈值均在 TRAIN 上确定。

    原论文方向假设 A/C/D 越大越有效、B 越小越有效；当前任务的监督目标不同，
    因此以 TRAIN 上 Youden J 最大为准选择方向，并同时保留 paper_direction
    与 adapted_direction_differs，避免低分被误当作实现错误。
    """
    paper_direction = dict(zip(OLIVARES_COLUMNS, (1.0, -1.0, 1.0, 1.0)))
    out = {}
    for col in OLIVARES_COLUMNS:
        x = dev_df[col].to_numpy(float)
        y = dev_df[label_column].to_numpy(int)
        candidates = []
        for d in (1.0, -1.0):
            t, j = _scan_threshold(x, y, d)
            candidates.append((j, t, d))
        j, t, direction = max(candidates, key=lambda z: z[0])
        out[col] = {
            "threshold": float(t),
            "direction": float(direction),
            "paper_direction": float(paper_direction[col]),
            "youden_J": float(j),
            "adapted_direction_differs": bool(direction != paper_direction[col]),
        }
    return out


def predict_single(frame, thresholds: dict) -> np.ndarray:
    """返回 [0,1] 阈值分数（硬判定），用于 AUROC 只能为 0/1，故同时返回连续指标值。"""
    preds = []
    for col in OLIVARES_COLUMNS:
        cfg = thresholds[col]
        x = frame[col].to_numpy(float)
        preds.append((cfg["direction"] * x >= cfg["direction"] * cfg["threshold"]).astype(float))
    return np.asarray(preds)


class OlivaresFLS:
    """零阶 TSK 模糊逻辑系统（O2，adapted）。

    2 输入 (C,D)，每输入 3 个等距三角隶属函数构成完备划分，
    product t-norm；规则结论用原论文 reward/penalty 思想的批量版本更新。
    原论文输出标定误差，此处输出可靠概率，故为 adapted baseline。
    """

    def __init__(self, n_mf: int = 3, epochs: int = 60, lr: float = 0.5, seed: int = 0):
        self.n_mf = n_mf
        self.epochs = epochs
        self.lr = lr
        self.seed = seed
        self.lo_ = None
        self.hi_ = None
        self.R_ = None

    @staticmethod
    def _membership(x: np.ndarray, n_mf: int) -> np.ndarray:
        """完备三角划分：中心和为 0..1 等距，端点 MF 在边界截断，逐点和为 1。"""
        x = np.clip(np.asarray(x, float), 0.0, 1.0)
        centers = np.linspace(0.0, 1.0, n_mf)
        out = np.empty((len(x), n_mf), float)
        width = 1.0 / (n_mf - 1)
        for j, c in enumerate(centers):
            if j == 0:
                m = np.clip(1.0 - x / width, 0.0, 1.0)
            elif j == n_mf - 1:
                m = np.clip((x - (1.0 - width)) / width, 0.0, 1.0)
            else:
                m = np.clip(1.0 - np.abs(x - c) / width, 0.0, 1.0)
            out[:, j] = m
        # 保证完备划分（数值修正）
        s = out.sum(axis=1, keepdims=True)
        return out / np.maximum(s, 1e-12)

    def _firing(self, frame) -> np.ndarray:
        C = (frame["olivares_C"].to_numpy(float) - self.lo_[0]) / max(self.hi_[0] - self.lo_[0], 1e-12)
        D = (frame["olivares_D"].to_numpy(float) - self.lo_[1]) / max(self.hi_[1] - self.lo_[1], 1e-12)
        mc = self._membership(C, self.n_mf)
        md = self._membership(D, self.n_mf)
        alpha = (mc[:, :, None] * md[:, None, :]).reshape(len(frame), -1)
        return alpha / np.maximum(alpha.sum(axis=1, keepdims=True), 1e-12)

    def fit(self, dev_df, label_column: str = "reliable_label"):
        c = dev_df["olivares_C"].to_numpy(float)
        d = dev_df["olivares_D"].to_numpy(float)
        self.lo_ = np.array([np.nanpercentile(c, 1), np.nanpercentile(d, 1)])
        self.hi_ = np.array([np.nanpercentile(c, 99), np.nanpercentile(d, 99)])
        if self.hi_[0] <= self.lo_[0]:
            self.hi_[0] = self.lo_[0] + 1.0
        if self.hi_[1] <= self.lo_[1]:
            self.hi_[1] = self.lo_[1] + 1.0
        alpha = self._firing(dev_df)
        y = dev_df[label_column].to_numpy(float)
        self.R_ = np.full(self.n_mf ** 2, float(np.mean(y)))
        for _ in range(self.epochs):
            f = alpha @ self.R_
            self.R_ += self.lr * (alpha.T @ (y - f)) / max(len(y), 1)
            self.R_ = np.clip(self.R_, 0.0, 1.0)
        return self

    def predict_proba(self, frame) -> np.ndarray:
        if self.R_ is None:
            raise RuntimeError("OlivaresFLS not fitted")
        return np.clip(self._firing(frame) @ self.R_, 0.0, 1.0)


def fit_olivares_supervised(dev_df, kind: str = "logistic", seed: int = 0,
                            label_column: str = "reliable_label"):
    """O3：Olivares4 + 监督分类器（明确标记为改编基线，非原论文模型）。"""
    x = dev_df[list(OLIVARES_COLUMNS)].to_numpy(float)
    y = dev_df[label_column].to_numpy(int)
    w = dev_df.get("case_weight", np.ones(len(dev_df))).to_numpy(float)
    if kind == "logistic":
        model = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
        ])
    elif kind == "rf":
        model = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                           class_weight="balanced_subsample",
                                           random_state=seed, n_jobs=1)),
        ])
    else:
        raise ValueError(kind)
    model.fit(x, y, clf__sample_weight=w if kind == "logistic" else None)
    return model


def predict_olivares_supervised(model, frame) -> np.ndarray:
    return np.clip(model.predict_proba(frame[list(OLIVARES_COLUMNS)])[:, 1], 0.0, 1.0)
