"""Core12 configuration and frozen feature schema."""
from __future__ import annotations

from pathlib import Path

# Core10 base (first ten dimensions of Core12), fixed order.
RESIDUAL4 = ("res_rmse", "res_median_abs", "res_p90_abs", "res_tail_ratio")
GEOMETRY2 = ("center_offset_ratio", "axis_ratio_fit")
COVERAGE4 = ("dir_resultant", "dir_isotropy", "dir_pair_cos_p90", "dir_nn_angle_p90")
CORE10_FEATURES = RESIDUAL4 + GEOMETRY2 + COVERAGE4

CORE12_EXTRA = ("odr_rmse", "radial_rmse")
CORE12_FEATURES = CORE10_FEATURES + CORE12_EXTRA

# Ablation-only features (Core14); kept for audit completeness, not the formal method.
CORE14_EXTRA = ("alg_rmse", "robust_median_distance")
CORE14_FEATURES = CORE12_FEATURES + CORE14_EXTRA
TD4D_FEATURES = ("odr_rmse", "radial_rmse", "alg_rmse", "robust_median_distance")

BASELINE_FEATURES = {
    "residual4": RESIDUAL4,
    "coverage4": COVERAGE4,
    "residual_coverage8": RESIDUAL4 + COVERAGE4,
    "data_only7": (
        "data_n_points", "data_radial_cv", "data_cov_condition",
        "data_direction_isotropy", "data_direction_resultant",
        "data_pair_cos_p90", "data_nn_angle_p90",
    ),
    "olivares4": ("olivares_A", "olivares_B", "olivares_C", "olivares_D"),
}
OLIVARES_COLUMNS = ("olivares_A", "olivares_B", "olivares_C", "olivares_D")

FORBIDDEN_FEATURES = ("q_condition",)
SIMULATOR_METADATA = (
    "case_seed", "n", "coverage", "coverage_param", "shape_cond", "noise",
    "outlier_ratio", "outlier_type", "outlier_mag", "profile",
)
TRUTH_COLUMNS = ("surface_truth_error", "center_truth_error",
                 "shape_truth_error", "failure_ratio")
LABEL_COLUMN = "reliable_label"

DEFAULT_SEARCH_SPACE = {
    "n_estimators": [200, 800],
    "max_depth": [None, 10, 16, 24, 32, 40],
    "min_samples_split": [2, 20],
    "min_samples_leaf": [1, 10],
    "max_features": ["sqrt", 0.5, 0.75, 1.0],
    "bootstrap": [True, False],
    "class_weight": [None, "balanced", "balanced_subsample"],
    "max_samples": [0.5, 1.0],
}

RUN_ROOT = str(Path(__file__).resolve().parents[1] / "results" / "HAILI_FeatureFusion")
METHOD_NAME = "HAILI-Core12"
