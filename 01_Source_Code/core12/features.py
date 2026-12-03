"""Unified feature entry: Core12 (formal) and Core14 (ablation) share one implementation."""
from __future__ import annotations

import numpy as np

from .config import (CORE10_FEATURES, CORE12_FEATURES, CORE14_FEATURES,
                     CORE12_EXTRA, CORE14_EXTRA, TD4D_FEATURES)
from .traditional import (algebraic_rmse, orthogonal_rmse, radial_rmse,
                          robust_residuals, shell_residuals)


def compute_core10_from_fit(X, center, Q) -> dict:
    """First ten dimensions, identical to the frozen Core10 definition."""
    X = np.asarray(X, float)
    c = np.asarray(center, float)
    Q = np.asarray(Q, float)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) < 10 or not np.isfinite(X).all():
        raise ValueError("require finite N x 3 cloud, N>=10")
    if c.shape != (3,) or Q.shape != (3, 3):
        raise ValueError("bad fit dimensions")
    Q = (Q + Q.T) / 2.0
    ev, V = np.linalg.eigh(Q)
    if not np.all(np.isfinite(ev)) or ev[0] <= 0:
        raise ValueError("Q must be SPD")
    Z = X - c
    r = shell_residuals(X, c, Q)
    a = np.abs(r)
    med = float(np.median(a))
    sample_center = X.mean(axis=0)
    scale = max(float(np.median(np.linalg.norm(X - sample_center, axis=1))), 1e-10)
    sqrtQ = (V * np.sqrt(ev)) @ V.T
    U = Z @ sqrtQ
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    resultant = float(np.linalg.norm(np.mean(U, axis=0)))
    eig = np.maximum(np.linalg.eigvalsh((U.T @ U) / len(U)), 0.0)
    isotropy = float(eig[0] / max(eig[-1], 1e-12))
    dots = np.clip(U @ U.T, -1.0, 1.0)
    upper = dots[np.triu_indices(len(U), k=1)]
    p90 = float(np.quantile(upper, 0.90))
    np.fill_diagonal(dots, -np.inf)
    nearest = np.max(dots, axis=1)
    nn = float(np.quantile(np.arccos(np.clip(nearest, -1, 1)), 0.90))
    return {
        "res_rmse": float(np.sqrt(np.mean(r * r))),
        "res_median_abs": med,
        "res_p90_abs": float(np.quantile(a, 0.90)),
        "res_tail_ratio": float(np.quantile(a, 0.90) / max(med, 1e-10)),
        "center_offset_ratio": float(np.linalg.norm(c - sample_center) / scale),
        "axis_ratio_fit": float(np.sqrt(ev[-1] / ev[0])),
        "dir_resultant": resultant,
        "dir_isotropy": isotropy,
        "dir_pair_cos_p90": p90,
        "dir_nn_angle_p90": nn,
    }


def compute_row(X, center, Q) -> dict:
    """Compute all formal and ablation features from (X,c,Q) only."""
    out = compute_core10_from_fit(X, center, Q)
    out["odr_rmse"] = orthogonal_rmse(X, center, Q)
    out["radial_rmse"] = radial_rmse(X, center, Q)
    out["alg_rmse"] = algebraic_rmse(X, center, Q)
    out["robust_median_distance"] = robust_residuals(X, center, Q)["robust_median"]
    return out


SCHEMAS = {
    "core10": CORE10_FEATURES,
    "core12": CORE12_FEATURES,
    "core14": CORE14_FEATURES,
    "td4d": TD4D_FEATURES,
}


def columns(model: str):
    if model not in SCHEMAS:
        raise ValueError(f"unknown feature schema: {model}")
    return list(SCHEMAS[model])


def assert_schema(model: str, cols) -> None:
    missing = [c for c in columns(model) if c not in list(cols)]
    if missing:
        raise ValueError(f"{model}: missing features {missing}")


def feature_matrix(df, model: str) -> np.ndarray:
    cols = columns(model)
    assert_schema(model, df.columns)
    return np.asarray(df[cols], dtype=float)


def core10_matrix(df) -> np.ndarray:
    return feature_matrix(df, "core10")


def rotate_random(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Qm, _ = np.linalg.qr(A)
    return Qm


def attach_all(archive, subset: str, df, log=None):
    """Attach all geometry features to candidates; only reads X and candidate (c,Q)."""
    out = df.copy()
    for c in CORE12_EXTRA + CORE14_EXTRA:
        out[c] = np.nan
    pairs = out[["case_id", "case_index"]].drop_duplicates("case_id")
    total = len(pairs)
    for i, (cid, idx) in enumerate(pairs.itertuples(index=False, name=None)):
        X = archive.case_x(subset, int(idx))
        with archive._open_binary(f"{subset}/fits/{int(idx):06d}.npz") as f:
            with np.load(f, allow_pickle=True) as z:
                fitters = np.array(z["fitters"], copy=True)
                centers = np.array(z["center"], copy=True)
                Qs = np.array(z["Q"], copy=True)
        rows = out.index[out.case_id.eq(cid)]
        for r in rows:
            j = np.flatnonzero(fitters == out.at[r, "fitter"])
            if not len(j):
                continue
            vals = compute_row(X, centers[int(j[0])], Qs[int(j[0])])
            for c in CORE12_EXTRA + CORE14_EXTRA:
                out.at[r, c] = vals[c]
        if log and (i + 1) % 1000 == 0:
            log(f"  core12 features {subset}: {i+1}/{total} cases")
    if log:
        log(f"  core12 features {subset} done: {total} cases")
    return out
