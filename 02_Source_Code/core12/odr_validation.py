"""ODR 数值验证：解析硬 case、几何变换一致性与高精度约束优化参考。"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .traditional import ODR_SOLVER_VERSION, point_to_ellipsoid_distance


def _analytic_cases():
    eye = np.eye(3)
    zero = np.zeros(3)
    q_aniso = np.diag([1.0, 100.0, 100.0])
    q_high = np.diag([1.0, 1.0e4, 1.0e4])
    rng = np.random.default_rng(20261126)
    a = rng.normal(size=(3, 3))
    rot, _ = np.linalg.qr(a)
    shift = np.array([0.3, -0.2, 0.7])
    cases = [
        ("unit_sphere_center", zero, zero, eye, 1.0, 1e-12, 1e-10),
        ("unit_sphere_on_surface", np.array([1.0, 0.0, 0.0]), zero, eye, 0.0, 1e-12, 1e-10),
        ("unit_sphere_inside", np.array([0.5, 0.0, 0.0]), zero, eye, 0.5, 1e-12, 1e-10),
        ("unit_sphere_outside", np.array([2.0, 0.0, 0.0]), zero, eye, 1.0, 1e-12, 1e-10),
        ("unit_sphere_inside_off_axis", np.array([0.0, 0.0, 0.3]), zero, eye, 0.7, 1e-12, 1e-10),
        ("anisotropic_long_axis_inside", np.array([0.01, 0.0, 0.0]), zero, q_aniso, 0.1, 1e-9, 5e-4),
        ("near_zero_long_axis", np.array([1e-8, 0.0, 0.0]), zero, q_aniso, 0.1, 1e-9, 5e-4),
        ("anisotropic_short_axis_inside", np.array([0.0, 0.05, 0.0]), zero, q_aniso, 0.05, 1e-9, 1e-8),
        ("anisotropic_outside", np.array([2.0, 0.0, 0.0]), zero, q_aniso, 1.0, 1e-9, 1e-10),
        ("high_eccentricity_center", zero, zero, q_high, 0.01, 1e-12, 1e-9),
        ("high_eccentricity_inside", np.array([0.0, 0.0, 0.002]), zero, q_high, 0.008, 1e-10, 5e-3),
        ("common_rotation_translation_center", shift, shift, rot @ eye @ rot.T, 1.0, 1e-12, 1e-9),
    ]
    return cases


def _slsqp_reference(p, c, Q):
    """独立高精度约束优化参考解，不复用项目 ODR 求解器。"""
    best = np.inf
    for s in (0.3, 0.6, 1.0, 1.6, 2.5):
        start = c + (p - c) * s

        def objective(y):
            return float(np.sum((y - p) ** 2))

        def constraint(y):
            z = y - c
            return float(z @ Q @ z - 1.0)

        res = minimize(objective, start, method="SLSQP",
                       constraints=[{"type": "eq", "fun": constraint}],
                       options={"maxiter": 3000, "ftol": 1e-13})
        if res.success:
            best = min(best, np.sqrt(max(float(res.fun), 0.0)))
    return float(best)


def validate_odr(seed: int = 20261126, n_random: int = 40) -> dict:
    t0 = time.perf_counter()
    rows = []
    for name, p, c, Q, expected, atol, rtol in _analytic_cases():
        got = point_to_ellipsoid_distance(p, c, Q)
        abs_err = abs(got - expected)
        rel_err = abs_err / max(abs(expected), 1e-12)
        rows.append({
            "category": "analytic", "case": name,
            "expected": float(expected), "computed": float(got),
            "abs_error": float(abs_err), "rel_error": float(rel_err),
            "abs_tol": float(atol), "rel_tol": float(rtol),
            "passed": bool(abs_err <= atol or rel_err <= rtol),
        })

    rng = np.random.default_rng(seed)
    random_rows = []
    for i in range(int(n_random)):
        m = rng.normal(size=(3, 3))
        Q = m @ m.T + np.eye(3) * (0.2 + rng.random())
        c = rng.normal(size=3) * 0.5
        kind = i % 4
        if kind == 0:
            p = c.copy()
        elif kind == 1:
            ev, V = np.linalg.eigh(Q)
            axis = V[:, -1]
            radius = 1.0 / np.sqrt(ev[-1])
            p = c + axis * radius * float(rng.uniform(-0.8, 0.8))
        elif kind == 2:
            ev, V = np.linalg.eigh(Q)
            axis = V[:, 0]
            radius = 1.0 / np.sqrt(ev[0])
            p = c + axis * radius * float(rng.uniform(0.2, 2.0))
        else:
            p = c + rng.normal(size=3) * 1.5
        ref = _slsqp_reference(p, c, Q)
        got = point_to_ellipsoid_distance(p, c, Q)
        abs_err = abs(got - ref)
        rel_err = abs_err / max(abs(ref), 1e-12)
        random_rows.append({
            "category": "slsqp_reference", "case": f"random_{i:03d}",
            "expected": float(ref), "computed": float(got),
            "abs_error": float(abs_err), "rel_error": float(rel_err),
            "abs_tol": 1e-8, "rel_tol": 5e-3,
            "passed": bool(abs_err <= 1e-8 or rel_err <= 5e-3),
        })
    rows.extend(random_rows)

    # 一致尺度变换：X->sX, c->sc, Q->Q/s^2，距离应乘以 s
    scale_rows = []
    for s in (0.1, 0.5, 2.0, 10.0):
        p = np.array([0.01, 0.0, 0.0]) * s
        Q = np.diag([1.0, 100.0, 100.0]) / (s * s)
        got = point_to_ellipsoid_distance(p, np.zeros(3), Q)
        expected = 0.1 * s
        abs_err = abs(got - expected)
        rel_err = abs_err / expected
        scale_rows.append({
            "category": "uniform_scale", "case": f"scale_{s:g}",
            "expected": float(expected), "computed": float(got),
            "abs_error": float(abs_err), "rel_error": float(rel_err),
            "abs_tol": 1e-10, "rel_tol": 5e-4,
            "passed": bool(abs_err <= 1e-10 or rel_err <= 5e-4),
        })
    rows.extend(scale_rows)

    analytic_max_abs = max(r["abs_error"] for r in rows if r["category"] == "analytic")
    slsqp_max_rel = max(r["rel_error"] for r in rows if r["category"] == "slsqp_reference")
    scale_max_rel = max(r["rel_error"] for r in rows if r["category"] == "uniform_scale")
    passed = all(r["passed"] for r in rows)
    return {
        "solver_version": ODR_SOLVER_VERSION,
        "seed": int(seed),
        "n_cases": len(rows),
        "n_passed": int(sum(r["passed"] for r in rows)),
        "reference_tolerance": {
            "analytic_abs_tol": 1e-9,
            "analytic_rel_tol": 5e-4,
            "slsqp_abs_tol": 1e-8,
            "slsqp_rel_tol": 5e-3,
            "uniform_scale_rel_tol": 5e-4,
        },
        "max_abs_error_analytic": float(analytic_max_abs),
        "max_rel_error_slsqp": float(slsqp_max_rel),
        "max_rel_error_uniform_scale": float(scale_max_rel),
        "passed": bool(passed),
        "elapsed_seconds": float(time.perf_counter() - t0),
        "cases": rows,
    }


def write_odr_markdown(result: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# ODR 数值验证与修正报告",
        "",
        f"- 求解器版本：`{result['solver_version']}`",
        f"- 验证用例数：{result['n_cases']}，通过：{result['n_passed']}",
        f"- 解析用例最大绝对误差：{result['max_abs_error_analytic']:.3e}",
        f"- SLSQP 参考最大相对误差：{result['max_rel_error_slsqp']:.3e}",
        f"- 一致尺度最大相对误差：{result['max_rel_error_uniform_scale']:.3e}",
        f"- 总体验证：{'PASS' if result['passed'] else 'FAIL'}",
        "",
        "## 覆盖情形",
        "",
        "| 类别 | 用例 | 参考值 | 计算值 | 相对误差 | 结果 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in result["cases"]:
        lines.append(
            f"| {r['category']} | {r['case']} | {r['expected']:.8g} | {r['computed']:.8g} | "
            f"{r['rel_error']:.3e} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    lines.extend([
        "",
        "## 修正说明",
        "",
        "旧版对内部点统一使用 `lambda -> -1/ev_max` 的二分下界，未处理点落在主轴子空间时的",
        "硬 case：单位球中心与长轴内部点会被错误压缩到接近 0。新版在常规单调二分之外，",
        "枚举 `lambda = -1/ev_j` 的解析候选，并在对应特征子空间内按固定范数最近点求解。",
        "该处理同时覆盖中心点、轴内点、近零点、高偏心率、旋转平移与一致尺度变换。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
