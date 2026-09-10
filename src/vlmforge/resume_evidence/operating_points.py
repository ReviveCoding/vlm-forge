# mypy: disable-error-code=import-untyped
from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

FloatArray = npt.NDArray[np.float64]


def select_threshold(
    y: FloatArray, probability: FloatArray, objective: str, target: float = 0.80
) -> float | None:
    thresholds = np.unique(probability)
    candidates: list[tuple[float, float, float]] = []
    for threshold in thresholds:
        label = probability >= threshold
        recall = float(recall_score(y, label, zero_division=0))
        precision = float(precision_score(y, label, zero_division=0))
        if (objective == "recall" and recall >= target) or (
            objective == "precision" and precision >= target
        ):
            candidates.append((float(threshold), precision, recall))
    if not candidates:
        return None
    if objective == "recall":
        return max(candidates, key=lambda item: (item[0], item[1]))[0]
    if objective == "precision":
        return max(candidates, key=lambda item: (item[2], item[1], item[0]))[0]
    raise ValueError(f"Unknown objective: {objective}")


def operating_metrics(y: FloatArray, probability: FloatArray, threshold: float) -> dict[str, float]:
    label = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, label, labels=[0, 1]).ravel()
    prevalence = float(y.mean())
    precision = float(precision_score(y, label, zero_division=0))
    recall = float(recall_score(y, label, zero_division=0))
    specificity = float(tn / (tn + fp)) if tn + fp else math.nan
    return {
        "n": float(len(y)),
        "prevalence": prevalence,
        "threshold": threshold,
        "flagged_rate": float(label.mean()),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fpr": 1 - specificity,
        "fnr": 1 - recall,
        "f1": float(f1_score(y, label, zero_division=0)),
        "balanced_accuracy": (recall + specificity) / 2,
        "lift": precision / prevalence if prevalence else math.nan,
    }


def topk_metrics(y: FloatArray, probability: FloatArray, fraction: float) -> dict[str, float]:
    count = max(1, int(math.ceil(len(y) * fraction)))
    chosen = np.argsort(-probability)[:count]
    positives = float(y.sum())
    precision = float(y[chosen].mean())
    prevalence = float(y.mean())
    return {
        "fraction": fraction,
        "n_selected": float(count),
        "capture": float(y[chosen].sum() / positives) if positives else math.nan,
        "precision": precision,
        "lift": precision / prevalence if prevalence else math.nan,
    }
