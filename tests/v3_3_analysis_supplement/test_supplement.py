from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vlmforge.v33_analysis.analysis import two_way_cluster_groups
from vlmforge.v33_analysis.constants import HEAVY, ROOT, SOURCE_COMMIT, V33_HEAVY
from vlmforge.v33_analysis.io import git, json_safe, sha256_file
from vlmforge.v33_analysis.metrics import (
    adjust_pvalues,
    curvature,
    exact_leave_one_out_spearman,
    ranked,
    safe_kendall,
    safe_spearman,
    selection_metrics,
    slice_metrics,
    transition_counts,
)
from vlmforge.v33_analysis.reconstruct import EXPECTED, HISTORICAL_PATHS


@pytest.mark.scientific_replay
def test_archived_source_hash_and_record_count() -> None:
    raw = V33_HEAVY / "utility/direct_utility.jsonl"
    assert sha256_file(raw) == EXPECTED["raw"]
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    assert len(records) == 384
    assert len({record["candidate_id"] for record in records}) == 384


@pytest.mark.scientific_replay
def test_historical_immutability_and_protected_absence() -> None:
    assert git("rev-parse", "vlm-forge-v3.3.0^{}") == SOURCE_COMMIT
    assert git("diff", SOURCE_COMMIT, "--", *HISTORICAL_PATHS) == ""
    assert not (V33_HEAVY / "protected").exists()


def test_rank_correlations_and_rank_shift() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": list("abcd"),
            "u_small": [1.0, 2.0, 4.0, 3.0],
            "u_reference": [1.0, 3.0, 4.0, 2.0],
        }
    )
    rho, _ = safe_spearman(frame.u_small, frame.u_reference)
    tau, _ = safe_kendall(frame.u_small, frame.u_reference)
    assert rho == pytest.approx(0.8)
    assert tau == pytest.approx(2 / 3)
    shift = ranked(frame.u_reference) - ranked(frame.u_small)
    assert shift.tolist() == [0.0, -1.0, 0.0, 1.0]


def test_topk_overlap_and_material_transitions() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": list("abcd"),
            "u_small": [0.004, 0.003, -0.004, 0.0],
            "u_reference": [0.005, -0.003, -0.005, 0.0],
        }
    )
    top = selection_metrics(frame, 0.5, top=True)
    assert top["jaccard"] == pytest.approx(1 / 3)
    transitions = transition_counts(frame)
    assert transitions["positive_to_harmful"] == 1
    assert transitions["positive_to_positive"] == 1
    assert transitions["harmful_to_harmful"] == 1
    assert transitions["neutral_to_neutral"] == 1


def test_curvature_formulas() -> None:
    result = curvature(pd.Series([0.01, -0.02]), pd.Series([0.03, -0.04]))
    assert result.curvature_residual.tolist() == pytest.approx([0.01, 0.0])
    assert result.linear_coefficient_a.tolist() == pytest.approx([0.5, -2.0])
    assert result.quadratic_coefficient_b.tolist() == pytest.approx([50.0, 0.0])
    assert result.normalized_rate_small.tolist() == pytest.approx([1.0, -2.0])
    assert result.normalized_rate_reference.tolist() == pytest.approx([1.5, -2.0])


def test_minimum_n_rules() -> None:
    for n, expected in [(9, "DISTRIBUTION_ONLY"), (10, "LOW_N"), (20, "FULL")]:
        frame = pd.DataFrame(
            {
                "candidate_id": [f"c{i}" for i in range(n)],
                "u_small": np.arange(n, dtype=float),
                "u_reference": np.arange(n, dtype=float),
                "absolute_rank_shift": np.zeros(n),
            }
        )
        result = slice_metrics(frame, str(n))
        assert result["interpretation_level"] == expected
        assert (result["spearman"] is None) == (n < 10)


def test_leave_one_out_influence() -> None:
    frame = pd.DataFrame(
        {
            "candidate_id": list("abcd"),
            "u_small": [1.0, 2.0, 3.0, 4.0],
            "u_reference": [1.0, 2.0, 4.0, 3.0],
        }
    )
    result = exact_leave_one_out_spearman(frame)
    assert len(result) == 4
    assert result.absolute_influence.is_monotonic_decreasing
    assert np.isfinite(result.rho_without_i).all()


def test_multiple_testing_corrections() -> None:
    pvalues = [0.001, 0.01, 0.2]
    holm = adjust_pvalues(pvalues, "holm")
    bh = adjust_pvalues(pvalues, "fdr_bh")
    assert holm == pytest.approx([0.003, 0.02, 0.2])
    assert bh == pytest.approx([0.003, 0.015, 0.2])


def test_two_way_cluster_group_construction() -> None:
    pair = pd.DataFrame({"candidate_id": ["a", "a", "b", "b"], "neighbor_id": ["x", "y", "x", "z"]})
    candidate, neighbor = two_way_cluster_groups(pair)
    assert candidate.tolist() == [0, 0, 1, 1]
    assert neighbor.tolist() == [0, 1, 0, 2]


@pytest.mark.scientific_replay
def test_canonical_reconstruction_counts_aggregation_and_decomposition() -> None:
    candidate_path = HEAVY / "canonical/candidate.parquet"
    pair_path = HEAVY / "canonical/candidate_neighbor_scale.parquet"
    if not candidate_path.exists() or not pair_path.exists():
        pytest.skip("Canonical supplement is created by the authoritative analysis replay")
    candidate = pd.read_parquet(candidate_path)
    pair = pd.read_parquet(pair_path)
    assert len(candidate) == 384
    assert len(pair) == 6144
    means = pair.groupby(["candidate_id", "eta_name"]).delta_ce.mean().unstack()
    joined = candidate.set_index("candidate_id").join(means)
    assert np.max(np.abs(joined.u_small - joined.eta_small)) <= 1e-12
    assert np.max(np.abs(joined.u_reference - joined.eta_reference)) <= 1e-12
    assert pair[pair.same_task].candidate_id.nunique() == int(
        (candidate.same_task_neighbor_count >= 1).sum()
    )
    assert pair[~pair.same_task].candidate_id.nunique() == 384
    transfer_path = HEAVY / "tables/CROSS_TASK_TRANSFER.parquet"
    if transfer_path.exists():
        transfer = pd.read_parquet(transfer_path)
        task_count = len(set(pair.candidate_task) | set(pair.neighbor_task))
        assert len(transfer) == task_count**2 == 64
        assert int(transfer.pair_count.sum()) == 3072
        graph = json.loads(
            (ROOT / "artifacts/v3.3-analysis-supplement/NEIGHBOR_GRAPH_SUMMARY.json").read_text()
        )
        assert graph["overlapping_candidate_pairs"] + graph["zero_overlap_candidate_pairs"] == 73536
        assert graph["two_way_vs_conventional_se_ratio"]["terms"] > 0
        assert "mad_robust_score_u_reference" in pd.read_csv(
            ROOT / "artifacts/v3.3-analysis-supplement/tables/RANK_SHIFT_TOP20.csv"
        )
        model_table = pd.read_csv(
            ROOT / "artifacts/v3.3-analysis-supplement/tables/EXPLANATORY_MODEL_RESULTS.csv"
        )
        assert set(model_table.evidence_class) == {"POSTHOC_EXPLORATORY_MODEL"}


def test_supplement_sources_are_isolated() -> None:
    for path in (ROOT / "src/vlmforge/v33_analysis", ROOT / "tests/v3_3_analysis_supplement"):
        assert path.is_dir()
    assert Path("artifacts/v3.3-analysis-supplement").parts[1] != "v3.3"


def test_nonfinite_json_diagnostics_are_explicitly_undefined() -> None:
    assert json_safe({"finite": 1.0, "undefined": float("nan")}) == {
        "finite": 1.0,
        "undefined": None,
    }
