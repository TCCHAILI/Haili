"""HAILI-Core12 quality tests (schema, geometry, leakage, reproducibility)."""
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from core12.config import (CORE10_FEATURES, CORE12_FEATURES, CORE14_FEATURES,
                           LABEL_COLUMN, FORBIDDEN_FEATURES, TRUTH_COLUMNS)
from core12.features import (columns, feature_matrix, compute_core10_from_fit,
                             rotate_random, shell_residuals)
from core12.traditional import orthogonal_rmse, radial_rmse, sampson_rmse_raw, taubin_rmse_raw


def high_precision_odr(points, center, Q):
    ds = []
    for p in points:
        def obj(y):
            return float(np.sum((y - p) ** 2))
        def con(y):
            z = y - center
            return float(z @ Q @ z - 1.0)
        best = np.inf
        for s in (0.5, 1.0, 2.0):
            res = minimize(obj, center + (p - center) * s, method="SLSQP",
                           constraints=[{"type": "eq", "fun": con}],
                           options={"maxiter": 2000, "ftol": 1e-12})
            if res.success:
                best = min(best, np.sqrt(max(res.fun, 0.0)))
        ds.append(best)
    return float(np.sqrt(np.mean(np.array(ds) ** 2)))


class TestCore12(unittest.TestCase):
    def test_01_core10_dimension(self):
        self.assertEqual(len(CORE10_FEATURES), 10)
        self.assertNotIn("q_condition", CORE10_FEATURES)

    def test_02_core12_dimension(self):
        self.assertEqual(len(CORE12_FEATURES), 12)
        self.assertEqual(CORE12_FEATURES[:10], tuple(CORE10_FEATURES))

    def test_03_core14_ablation_dimension(self):
        self.assertEqual(len(CORE14_FEATURES), 14)
        self.assertEqual(CORE14_FEATURES[:12], CORE12_FEATURES)

    def test_04_feature_matrix_shape(self):
        df = {c: np.arange(6) for c in CORE14_FEATURES}
        import pandas as pd
        d = pd.DataFrame(df)
        self.assertEqual(feature_matrix(d, "core10").shape, (6, 10))
        self.assertEqual(feature_matrix(d, "core12").shape, (6, 12))
        self.assertEqual(feature_matrix(d, "core14").shape, (6, 14))

    def test_05_no_truth_or_metadata(self):
        banned = set(TRUTH_COLUMNS) | set(FORBIDDEN_FEATURES)
        for f in CORE12_FEATURES:
            self.assertNotIn(f, banned)

    def test_06_sampson_taubin_identical(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(30, 3)); c = rng.normal(size=3)
        A = rng.normal(size=(3, 3)); Q = A @ A.T + np.eye(3)
        self.assertAlmostEqual(sampson_rmse_raw(X, c, Q), taubin_rmse_raw(X, c, Q), places=10)

    def test_07_sphere_inside_outside(self):
        X = np.array([[2., 0, 0], [.5, 0, 0], [0, 0, 3.]])
        for p, expected in zip(X, [1., .5, 2.]):
            ev, V = np.linalg.eigh(np.eye(3))
            # via helper in traditional
            from core12.traditional import _point_to_ellipsoid_distance
            self.assertAlmostEqual(_point_to_ellipsoid_distance(p, ev, V), expected, places=6)

    def test_08_odr_vs_optimizer(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(5, 3)) * 1.5
        c = np.array([.1, -.2, .3]); Q = np.diag([1., 4., 9.])
        s = max(np.median(np.linalg.norm(X - X.mean(0), axis=1)), 1e-10)
        got = orthogonal_rmse(X, c, Q, s) * s
        self.assertLess(abs(got - high_precision_odr(X, c, Q)) / got, .05)

    def test_09_invalid_q(self):
        self.assertTrue(np.isnan(orthogonal_rmse(np.ones((10, 3)), np.zeros(3),
                                                 np.diag([1., -1., 2.]))))

    def test_10_rotation_invariance(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(40, 3)); c = rng.normal(size=3)
        A = rng.normal(size=(3, 3)); Q = A @ A.T + np.eye(3)
        base = compute_core10_from_fit(X, c, Q)
        R = rotate_random(7)
        rot = compute_core10_from_fit(X @ R.T, c @ R.T, R @ Q @ R.T)
        self.assertLess(max(abs(base[k] - rot[k]) for k in base), 1e-8)

    def test_11_reproducible_seed(self):
        a = np.random.default_rng(42).random(10)
        b = np.random.default_rng(42).random(10)
        np.testing.assert_array_equal(a, b)

    def test_12_results_root_portable(self):
        from core12.config import RUN_ROOT
        self.assertTrue(Path(RUN_ROOT).is_absolute())
        self.assertTrue(Path(RUN_ROOT).as_posix().endswith("HAILI_FeatureFusion"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
