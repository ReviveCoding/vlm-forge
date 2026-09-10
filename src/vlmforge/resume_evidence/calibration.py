# mypy: disable-error-code=import-untyped
from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression

from vlmforge.resume_evidence.metrics import expected_calibration_error

FloatArray = npt.NDArray[np.float64]


def logit(probability: FloatArray) -> FloatArray:
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def fit_platt(y: FloatArray, oof_probability: FloatArray) -> LogisticRegression:
    model = LogisticRegression(C=1e6, solver="lbfgs", random_state=34_050_001)
    model.fit(logit(oof_probability).reshape(-1, 1), y)
    return model


def apply_platt(model: LogisticRegression, probability: FloatArray) -> FloatArray:
    return np.asarray(model.predict_proba(logit(probability).reshape(-1, 1))[:, 1], dtype=float)


def calibration_summary(y: FloatArray, probability: FloatArray) -> dict[str, float]:
    design = logit(probability).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        intercept, slope = math.nan, math.nan
    else:
        model = LogisticRegression(C=1e6, solver="lbfgs")
        model.fit(design, y)
        intercept = float(model.intercept_[0])
        slope = float(model.coef_[0, 0])
    return {
        "ece_5_quantile": expected_calibration_error(y, probability, bins=5),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }
