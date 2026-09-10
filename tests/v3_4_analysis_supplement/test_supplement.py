from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vlmforge.v34_analysis.constants import FINAL_TAG, HEAVY, ROOT, SOURCE_COMMIT
from vlmforge.v34_analysis.io import git, sha256_file
from vlmforge.v34_analysis.metrics import (
    adjust_pvalues,
    best_eta,
    ccc,
    curve_shape,
    icc,
    kendall_w,
    material_label,
    practical_eta_set,
    rollout_metrics,
)


def test_historical_source_and_tags_are_immutable() -> None:
    assert git("rev-parse", "vlm-forge-v3.4.0^{}") == SOURCE_COMMIT
    assert (
        git(
            "diff",
            "vlm-forge-v3.4.0",
            FINAL_TAG,
            "--",
            "artifacts/v3.4",
            "reports/v3.4",
            "src/vlmforge/v34",
            "tests/v3_4",
        )
        == ""
    )


def test_kendall_w_agreement_mixed_and_ties() -> None:
    perfect = np.array([[1, 10, 100], [2, 20, 200], [3, 30, 300]], dtype=float)
    mixed = np.array([[1, 3, 2], [2, 2, 3], [3, 1, 1]], dtype=float)
    tied = np.array([[1, 1, 2], [1, 1, 2], [2, 2, 1]], dtype=float)
    assert kendall_w(perfect) == pytest.approx(1.0)
    assert float(kendall_w(mixed) or 0) < 1.0
    assert kendall_w(tied) is not None
    assert 0 <= float(kendall_w(tied) or 0) <= 1


def test_ccc_and_icc() -> None:
    x = [1.0, 2.0, 3.0, 4.0]
    assert ccc(x, x) == pytest.approx(1.0)
    values = np.column_stack([x, x, x])
    assert icc(values, agreement=True) == pytest.approx(1.0)
    assert icc(values, agreement=False) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0, 0, 0, 0], "FLAT"),
        ([0, 0.002, 0.004, 0.006], "MONOTONE_INCREASING"),
        ([0.006, 0.004, 0.002, 0], "MONOTONE_DECREASING"),
        ([0, 0.004, 0.002, 0], "PEAKED"),
        ([0.004, 0, 0.002, 0.004], "VALLEY"),
        ([0, 0.004, 0, 0.004], "COMPLEX_NONMONOTONIC"),
    ],
)
def test_curve_shapes(values: list[float], expected: str) -> None:
    assert curve_shape(values) == expected


def test_best_eta_tie_and_practical_set() -> None:
    etas = [0.005, 0.01, 0.02, 0.04]
    values = [0, 0.002, 0.002, 0.0015]
    assert best_eta(etas, values) == 0.01
    assert practical_eta_set(etas, values) == (0.01, 0.02, 0.04)


def test_rollout_edit_metrics() -> None:
    same = rollout_metrics([1, 2, 3], [1, 2, 3])
    different = rollout_metrics([1, 2, 3], [1, 4])
    assert same["exact_equal"] is True
    assert same["edit_similarity"] == 1
    assert different["exact_equal"] is False
    assert different["lcp_fraction"] == pytest.approx(1 / 3)


def test_material_and_multiplicity() -> None:
    assert material_label(0.001) == "positive"
    assert material_label(-0.001) == "harmful"
    assert material_label(0) == "neutral"
    assert adjust_pvalues([0.001, 0.01, 0.2], "holm") == pytest.approx([0.003, 0.02, 0.2])


@pytest.mark.scientific_replay
def test_canonical_counts_pair_aggregation_and_guards() -> None:
    canonical = HEAVY / "canonical"
    if not canonical.exists():
        pytest.skip("Run supplement replay first")
    cell = pd.read_parquet(canonical / "CELL_CANONICAL.parquet")
    pair = pd.read_parquet(canonical / "PAIR_CANONICAL.parquet")
    assert len(cell) == 3072
    assert len(pair) == 24576
    means = pair.groupby(["cohort", "candidate_id", "state_id", "eta_requested"]).improvement.mean()
    utility = cell.set_index(["cohort", "candidate_id", "state_id", "eta_requested"]).utility_local
    assert float((means - utility).abs().max()) <= 1e-12
    assert not cell.protected_data_accessed.any()
    assert cell.restoration_exact.all()


def test_checkpoint_and_replication_guards() -> None:
    terminal = ROOT / "artifacts/v3.4-analysis-supplement/TERMINAL_STATE.json"
    if not terminal.exists():
        pytest.skip("Run supplement replay first")
    record = json.loads(terminal.read_text())
    assert record["source_cp05"] == "FAIL"
    assert record["new_scientific_gpu_work"] is False
    assert record["model_inference_training_kd_opd"] is False
    assert record["protected_public_access"] is False
    model = pd.read_csv(
        ROOT / "artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_RESULTS.csv"
    )
    assert model.configs_for_target.max() <= 12
    assert model.replication_evaluations.max() == 1


@pytest.mark.scientific_replay
def test_source_hashes_match_archived_checkpoint() -> None:
    cp05 = json.loads(
        (ROOT / "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json").read_text()
    )
    raw = Path(
        "/home/bjw-0/vlm-forge-heavy/v3.4/7b0d39700c99d1c0f39b7a3d2111ab1abb7f04c0a780ca7bff90e6a7aed90ece/evidence/sealed_replication/transactions.jsonl"
    )
    assert sha256_file(raw) == cp05["canonical_hashes"]["transactions_jsonl_sha256"]
