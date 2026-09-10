from __future__ import annotations

import numpy as np

from vlmforge.resume_evidence.bootstrap import (
    candidate_bootstrap,
    stratified_candidate_bootstrap,
)
from vlmforge.resume_evidence.metrics import expected_calibration_error
from vlmforge.resume_evidence.operating_points import select_threshold


def test_candidate_block_bootstrap_preserves_whole_blocks() -> None:
    candidate = np.array(["a", "a", "b", "b"])
    values = np.array([1.0, 1.0, 3.0, 3.0])
    draws = candidate_bootstrap(
        candidate,
        lambda index: float(values[index].mean()),
        iterations=100,
        seed=17,
    )
    assert set(draws).issubset({1.0, 2.0, 3.0})


def test_stratified_bootstrap_keeps_both_classes() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0])
    draws = stratified_candidate_bootstrap(
        y,
        lambda index: float(len(np.unique(y[index]))),
        iterations=100,
        seed=19,
    )
    assert np.all(draws == 2)


def test_ece_quantile_bins() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0])
    perfect = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, perfect, bins=2) == 0.0


def test_development_threshold_selection_rules() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0, 1.0])
    probability = np.array([0.1, 0.4, 0.5, 0.8, 0.9])
    recall_threshold = select_threshold(y, probability, "recall", 0.80)
    precision_threshold = select_threshold(y, probability, "precision", 0.80)
    assert recall_threshold == 0.5
    assert precision_threshold == 0.5


def test_unsupported_precision_operating_point() -> None:
    y = np.array([0.0, 1.0])
    probability = np.array([0.9, 0.1])
    assert select_threshold(y, probability, "precision", 0.80) is None
