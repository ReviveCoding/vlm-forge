from __future__ import annotations

import pandas as pd
import pytest
import torch

from vlmforge.v32.utility import _gradient_metrics, _spearman, _stratified


def test_stratified_selects_exact_unique_count_across_groups() -> None:
    rows = [
        {
            "example_id": f"{family}-{difficulty}-{index}",
            "split_role": "gate_train",
            "task_family": family,
            "difficulty": difficulty,
        }
        for family in ("count", "geometry")
        for difficulty in ("easy", "hard")
        for index in range(4)
    ]
    selected = _stratified(pd.DataFrame(rows), "gate_train", 10)

    assert len(selected) == 10
    assert selected.example_id.nunique() == 10
    assert set(selected.task_family) == {"count", "geometry"}
    assert set(selected.difficulty) == {"easy", "hard"}


def test_gradient_metrics_reports_alignment_and_norms() -> None:
    cosine, left_norm, right_norm, projection = _gradient_metrics(
        [torch.tensor([3.0, 4.0])], [torch.tensor([6.0, 8.0])]
    )

    assert cosine == pytest.approx(1.0)
    assert left_norm == pytest.approx(5.0)
    assert right_norm == pytest.approx(10.0)
    assert projection == pytest.approx(5.0)


def test_spearman_tracks_monotonic_direction() -> None:
    assert _spearman([1.0, 2.0, 3.0], [9.0, 8.0, 7.0]) == pytest.approx(-1.0)
