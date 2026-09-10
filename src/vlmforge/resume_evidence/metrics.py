# mypy: disable-error-code=import-untyped
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

FloatArray = npt.NDArray[np.float64]


def percentile_ci(values: Sequence[float] | FloatArray) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return math.nan, math.nan
    low, high = np.quantile(array, [0.025, 0.975])
    return float(low), float(high)


def safe_spearman(y: FloatArray, prediction: FloatArray) -> float:
    if len(y) < 2 or np.all(y == y[0]) or np.all(prediction == prediction[0]):
        return math.nan
    value = stats.spearmanr(y, prediction).statistic
    return float(value)


def classification_metrics(y: FloatArray, probability: FloatArray) -> dict[str, float]:
    label = (probability >= 0.5).astype(int)
    both = len(np.unique(y)) == 2
    return {
        "auroc": float(roc_auc_score(y, probability)) if both else math.nan,
        "auprc": float(average_precision_score(y, probability)) if both else math.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, label)),
        "precision": float(precision_score(y, label, zero_division=0)),
        "recall": float(recall_score(y, label, zero_division=0)),
        "f1": float(f1_score(y, label, zero_division=0)),
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, np.clip(probability, 1e-12, 1 - 1e-12))),
    }


def regression_metrics(y: FloatArray, prediction: FloatArray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y, prediction)),
        "spearman": safe_spearman(y, prediction),
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(math.sqrt(mean_squared_error(y, prediction))),
    }


def expected_calibration_error(y: FloatArray, probability: FloatArray, bins: int = 5) -> float:
    if bins < 1:
        raise ValueError("bins must be positive")
    order = np.argsort(probability)
    groups = np.array_split(order, bins)
    return float(
        sum(
            len(group) / len(y) * abs(float(y[group].mean()) - float(probability[group].mean()))
            for group in groups
            if len(group)
        )
    )
