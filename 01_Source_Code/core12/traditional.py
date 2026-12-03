"""传统几何距离基线（严格由 (X, 候选椭球) 计算，不含真值/fitter/模拟器元数据）。

层次一（无学习）：
  Algebraic residual RMSE、Sampson RMSE、Taubin approximation、
  Orthogonal (true point-to-ellipsoid) RMSE、Radial RMSE、Robust residuals。
层次二在 evaluation.fit_baselines 中用同容量监督模型控制学习容量。

Sampson = |r| / ||grad f||，Taubin = |r| / ||grad f||^2（平方代数近似的不同归一化），
二者数学相关，不能作为两个独立创新点；此处均作为前人方法基线列出。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

def shell_residuals(X, center, Q):
    Z = np.asarray(X, float) - np.asarray(center, float)
    return np.einsum("ni,ij,nj->n", Z, Q, Z) - 1.0


TRADITIONAL_COLUMNS = (
    "alg_rmse", "sampson_rmse_raw", "taubin_rmse_raw",
    "odr_rmse", "radial_rmse",
    "robust_median", "robust_trimmed", "robust_p90",
)


def _scale(X: np.ndarray) -> float:
    c = X.mean(axis=0)
    return max(float(np.median(np.linalg.norm(X - c, axis=1))), 1e-10)


def algebraic_rmse(X, center, Q, scale=None) -> float:
    X = np.asarray(X, float)
    r = shell_residuals(X, center, Q)
    s = _scale(X) if scale is None else scale
    return float(np.sqrt(np.mean(r * r)) / s)


def sampson_rmse_raw(X, center, Q, scale=None) -> float:
    X = np.asarray(X, float)
    c = np.asarray(center, float); Q = np.asarray(Q, float)
    Z = X - c
    r = shell_residuals(X, c, Q)
    grad = 2.0 * (Z @ Q)
    d = np.abs(r) / np.maximum(np.linalg.norm(grad, axis=1), 1e-12)
    s = _scale(X) if scale is None else scale
    return float(np.sqrt(np.mean(d * d)) / s)


def taubin_rmse_raw(X, center, Q, scale=None) -> float:
    X = np.asarray(X, float)
    c = np.asarray(center, float); Q = np.asarray(Q, float)
    Z = X - c
    r = shell_residuals(X, c, Q)
    grad = 2.0 * (Z @ Q)
    g2 = np.maximum(np.sum(grad * grad, axis=1), 1e-24)
    d2 = r * r / g2
    s = _scale(X) if scale is None else scale
    return float(np.sqrt(np.mean(d2)) / s)


ODR_SOLVER_VERSION = "hard-case-bisection-v2"


def _ellipsoid_distances_principal(P: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """点到椭球表面的最短欧氏距离（主轴坐标系，向量化）。

    对常规情形求解 KKT 单调方程
        sum_j ev_j p_j^2 / (1 + lambda ev_j)^2 = 1,  lambda > -1/ev_max。
    对“硬 case”（点在某个主轴子空间内，使上述 lambda 撞到极点）额外枚举
    lambda = -1/ev_j 的解析候选，避免中心点、轴内点和近零点被错误压缩到 0。
    """
    P = np.asarray(P, float)
    ev = np.asarray(ev, float)
    n = len(P)
    if n == 0:
        return np.empty(0, float)
    out = np.full(n, np.inf, float)

    # ---- 常规分支：lambda 在 (-1/ev_max, +inf) 内单调二分
    lo0 = -1.0 / ev[-1] * (1.0 - 1e-12)
    q = np.sum(P * P * ev, axis=1)
    hi0 = np.maximum(1.0, np.sqrt(np.maximum(q, 1.0)) * 10.0)
    den_lo = np.maximum(1.0 + lo0 * ev, 1e-14)
    h_lo = np.sum(ev * P * P / (den_lo * den_lo), axis=1)
    active = h_lo > 1.0
    if active.any():
        lo = np.full(int(active.sum()), lo0, float)
        hi = hi0[active]
        Pa = P[active]
        for _ in range(90):
            lam = 0.5 * (lo + hi)
            den = np.maximum(1.0 + lam[:, None] * ev[None, :], 1e-14)
            g = np.sum((ev[None, :] * Pa * Pa) / (den * den), axis=1)
            lo = np.where(g > 1.0, lam, lo)
            hi = np.where(g > 1.0, hi, lam)
        lam = 0.5 * (lo + hi)
        den = np.maximum(1.0 + lam[:, None] * ev[None, :], 1e-14)
        Y = Pa / den
        out[active] = np.linalg.norm(Pa - Y, axis=1)

    # ---- 硬 case 分支：lambda = -1/ev_j，且点在对应特征子空间内投影为零
    tol_group = 1e-9 * max(1.0, float(ev[-1]))
    groups = [[0]]
    for i in range(1, len(ev)):
        if abs(ev[i] - ev[groups[-1][0]]) <= tol_group:
            groups[-1].append(i)
        else:
            groups.append([i])
    p_norm = np.linalg.norm(P, axis=1)
    hard_tol = 1e-8 * np.maximum(1.0, p_norm)
    for g in groups:
        mask = np.zeros(len(ev), bool)
        mask[g] = True
        other = np.flatnonzero(~mask)
        p_sub_norm = np.linalg.norm(P[:, g], axis=1)
        eligible = p_sub_norm <= hard_tol
        if not eligible.any():
            continue
        den = 1.0 - ev[other] / ev[g[0]]
        Y_other = P[:, other] / den
        contrib = np.sum(ev[other] * Y_other * Y_other, axis=1)
        rem = 1.0 - contrib
        valid = eligible & (rem >= -1e-9)
        if not valid.any():
            continue
        R = np.sqrt(np.clip(rem[valid], 0.0, None) / ev[g[0]])
        ps = p_sub_norm[valid]
        d_sub = np.where(ps > 1e-300, np.abs(R - ps), R)
        d_other = np.sum((Y_other[valid] - P[valid][:, other]) ** 2, axis=1)
        cand = np.sqrt(np.maximum(d_other + d_sub * d_sub, 0.0))
        idx = np.flatnonzero(valid)
        out[idx] = np.minimum(out[idx], cand)

    return out


def point_to_ellipsoid_distance(z, center, Q) -> float:
    """单点主入口；返回未归一化的真实最短距离。"""
    z = np.asarray(z, float)
    c = np.asarray(center, float)
    Q = np.asarray(Q, float)
    Q = (Q + Q.T) / 2.0
    ev, V = np.linalg.eigh(Q)
    if not np.all(np.isfinite(ev)) or ev[0] <= 0:
        return float("nan")
    ev = np.maximum(ev, 1e-12)
    p = V.T @ (z - c)
    return float(_ellipsoid_distances_principal(p[None, :], ev)[0])


def _point_to_ellipsoid_distance(z: np.ndarray, ev: np.ndarray, V: np.ndarray) -> float:
    """兼容旧测试接口；ev 为 Q 特征值，V 为特征向量。"""
    ev = np.maximum(np.asarray(ev, float), 1e-12)
    p = np.asarray(V, float).T @ np.asarray(z, float)
    return float(_ellipsoid_distances_principal(p[None, :], ev)[0])


def orthogonal_rmse(X, center, Q, scale=None) -> float:
    """点到椭球表面的真实正交距离 RMSE（无量纲，ODR-corrected）。"""
    X = np.asarray(X, float)
    c = np.asarray(center, float); Q = np.asarray(Q, float)
    Q = (Q + Q.T) / 2.0
    ev, V = np.linalg.eigh(Q)
    if not np.all(np.isfinite(ev)) or ev[0] <= 0:
        return float("nan")
    ev = np.maximum(ev, 1e-12)
    P = (X - c) @ V
    dist = _ellipsoid_distances_principal(P, ev)
    s = _scale(X) if scale is None else scale
    return float(np.sqrt(np.mean(dist * dist)) / s)


def legacy_orthogonal_rmse(X, center, Q, scale=None) -> float:
    """历史 ODR 求解器（含内部点/主轴硬 case 缺陷），仅用于影响审计，禁止用于正式特征。"""
    X = np.asarray(X, float)
    c = np.asarray(center, float); Q = np.asarray(Q, float)
    Q = (Q + Q.T) / 2.0
    ev, V = np.linalg.eigh(Q)
    if not np.all(np.isfinite(ev)) or ev[0] <= 0:
        return float("nan")
    ev = np.maximum(ev, 1e-12)
    P = (X - c) @ V
    q = np.sum(P * P * ev, axis=1)
    lo = np.full(len(P), -1.0 / ev.max() * (1 - 1e-10))
    hi = np.maximum(1.0, np.sqrt(np.maximum(q, 1.0)) * 10.0)
    for _ in range(70):
        lam = 0.5 * (lo + hi)
        den = np.maximum(1.0 + lam[:, None] * ev[None, :], 1e-12)
        g = np.sum((ev[None, :] * P * P) / (den * den), axis=1)
        lo = np.where(g > 1.0, lam, lo)
        hi = np.where(g > 1.0, hi, lam)
    lam = 0.5 * (lo + hi)
    Y = P / np.maximum(1.0 + lam[:, None] * ev[None, :], 1e-12)
    dist = np.linalg.norm(P - Y, axis=1)
    s = _scale(X) if scale is None else scale
    return float(np.sqrt(np.mean(dist * dist)) / s)


def radial_rmse(X, center, Q, scale=None) -> float:
    """沿候选中心射线的表面距离 RMSE（无量纲）。"""
    X = np.asarray(X, float)
    c = np.asarray(center, float); Q = np.asarray(Q, float)
    Z = X - c
    r = np.linalg.norm(Z, axis=1)
    u = Z / np.maximum(r[:, None], 1e-12)
    qform = np.einsum("ni,ij,nj->n", u, Q, u)
    t = 1.0 / np.sqrt(np.maximum(qform, 1e-12))
    d = np.abs(r - t)
    s = _scale(X) if scale is None else scale
    return float(np.sqrt(np.mean(d * d)) / s)


def robust_residuals(X, center, Q, scale=None) -> dict:
    X = np.asarray(X, float)
    r = shell_residuals(X, center, Q)
    a = np.abs(r)
    s = _scale(X) if scale is None else scale
    trimmed = np.sort(a)[: max(1, int(0.9 * len(a)))]
    return {
        "robust_median": float(np.median(a) / s),
        "robust_trimmed": float(np.mean(trimmed) / s),
        "robust_p90": float(np.quantile(a, 0.90) / s),
    }


def traditional_features(X, center, Q) -> dict:
    Q = np.asarray(Q, float)
    Q = (Q + Q.T) / 2.0
    s = _scale(np.asarray(X, float))
    out = {
        "alg_rmse": algebraic_rmse(X, center, Q, s),
        "sampson_rmse_raw": sampson_rmse_raw(X, center, Q, s),
        "taubin_rmse_raw": taubin_rmse_raw(X, center, Q, s),
        "odr_rmse": orthogonal_rmse(X, center, Q, s),
        "radial_rmse": radial_rmse(X, center, Q, s),
    }
    out.update(robust_residuals(X, center, Q, s))
    return out


def attach_traditional(archive, subset: str, df, log=None) -> "object":
    """按 case 读取原始 X 与候选椭球，追加传统距离列。只读取，不改原数据。"""
    import pandas as pd
    out = df.copy()
    for col in TRADITIONAL_COLUMNS:
        out[col] = np.nan
    pairs = out[["case_id", "case_index"]].drop_duplicates("case_id")
    total = len(pairs)
    done = 0
    for cid, idx in pairs.itertuples(index=False, name=None):
        X = archive.case_x(subset, int(idx))
        with archive._open_binary(f"{subset}/fits/{int(idx):06d}.npz") as f:
            with np.load(f, allow_pickle=True) as z:
                fitters = z["fitters"]; centers = z["center"]; Qs = z["Q"]
        rows = out.index[out["case_id"].eq(cid)]
        for r in rows:
            fitter = out.at[r, "fitter"]
            j = np.flatnonzero(fitters == fitter)
            if not len(j):
                continue
            j = int(j[0])
            vals = traditional_features(X, centers[j], Qs[j])
            for k, v in vals.items():
                out.at[r, k] = v
        done += 1
        if log is not None and done % 1000 == 0:
            log(f"  traditional {subset}: {done}/{total} cases")
    if log is not None:
        log(f"  traditional {subset} done: {done} cases")
    return out
