"""正式训练：完整 TRAIN 拟合 RF + 独立 CALIBRATION sigmoid 校准。"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from .config import CORE10_FEATURES, LABEL_COLUMN
from .features import core10_matrix


def build_rf(params: dict) -> Pipeline:
    p = {k: v for k, v in params.items() if k not in {"random_state", "n_jobs"}}
    model = RandomForestClassifier(**p, random_state=int(params.get("random_state", 0)),
                                   n_jobs=int(params.get("n_jobs", 1)))
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", model),
    ])


def fit_rf(train_df, params: dict):
    X = core10_matrix(train_df)
    y = train_df[LABEL_COLUMN].to_numpy(int)
    if np.unique(y).size != 2:
        raise ValueError("TRAIN must contain both classes")
    return build_rf(params).fit(X, y)


def fit_sigmoid_calibrator(rf_model, calibration_df):
    """严格独立校准：CALIBRATION 不参与 RF 训练。"""
    X = core10_matrix(calibration_df)
    y = calibration_df[LABEL_COLUMN].to_numpy(int)
    if np.unique(y).size != 2:
        raise ValueError("CALIBRATION must contain both classes")
    try:
        from sklearn.frozen import FrozenEstimator
        cal = CalibratedClassifierCV(FrozenEstimator(rf_model), method="sigmoid")
    except ImportError:
        cal = CalibratedClassifierCV(rf_model, method="sigmoid", cv="prefit")
    return cal.fit(X, y)


def predict_raw(model, df) -> np.ndarray:
    return np.clip(model.predict_proba(core10_matrix(df))[:, 1], 0.0, 1.0)


def save_models(model_dir, rf_model, cal_model, params: dict) -> None:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, model_dir / "rf_uncalibrated.joblib")
    joblib.dump({
        "calibrated": cal_model,
        "features": list(CORE10_FEATURES),
        "method": "HAILI-Core10",
        "params": params,
    }, model_dir / "haili_core10_calibrated.joblib")


class HAILIPredictor:
    """可直接加载并对新 (X, 候选椭球) 评分的推断入口。"""

    def __init__(self, path):
        obj = joblib.load(path)
        self.model = obj["calibrated"] if isinstance(obj, dict) else obj
        self.features = list(obj.get("features", CORE10_FEATURES)) if isinstance(obj, dict) else list(CORE10_FEATURES)

    def predict_dataframe(self, df) -> np.ndarray:
        if list(self.features) != list(CORE10_FEATURES):
            raise ValueError("loaded model feature schema differs from Core10")
        return np.clip(self.model.predict_proba(df[list(CORE10_FEATURES)])[:, 1], 0.0, 1.0)

    def predict_matrix(self, X10: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict_proba(np.asarray(X10, float))[:, 1], 0.0, 1.0)
