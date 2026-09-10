from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from vlmforge.v34.analysis import material, regime
from vlmforge.v34.control import ART, ROOT, identity
from vlmforge.v34.global_eta import select_global_eta
from vlmforge.v34.utility import ETAS, STATE_IDS, expected_keys


def read_yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "research/v3.4" / name).read_text())


def test_three_states_and_four_eta_order() -> None:
    mappings = [{"candidate_id": "a"}, {"candidate_id": "b"}]
    assert STATE_IDS == ["S1", "S2", "S3"]
    assert ETAS == [0.005, 0.01, 0.02, 0.04]
    assert expected_keys(mappings) == [
        (state, candidate, eta) for state in STATE_IDS for candidate in ["a", "b"] for eta in ETAS
    ]


def test_curve_materiality_and_regime_labels() -> None:
    assert material(0.001) == "HELPFUL"
    assert material(-0.001) == "HARMFUL"
    assert material(0.000999) == "NEUTRAL"
    assert regime([0.002] * 10 + [0.0] * 2, 10) == "ROBUST_HELPFUL"
    assert regime([-0.002] * 10 + [0.0] * 2, 10) == "ROBUST_HARMFUL"
    assert regime([0.002, -0.002] + [0.0] * 10, 10) == "SCALE_OR_STATE_SENSITIVE"
    assert regime([0.0] * 12, 10) == "UNCERTAIN_MIXED"


@pytest.mark.scientific_replay
def test_candidate_split_and_strict_same_task_neighborhoods() -> None:
    pointer = json.loads((ART / "data/FORGEMM_V34.json").read_text())
    directory = Path(pointer["path"])
    frame = pd.read_parquet(directory / "rows.parquet").set_index("example_id")
    mappings = json.loads((directory / "NEIGHBORHOODS.json").read_text())["mappings"]
    assert len(mappings) == 256
    assert sum(item["cohort"] == "development" for item in mappings) == 192
    assert sum(item["cohort"] == "sealed_replication" for item in mappings) == 64
    for mapping in mappings:
        candidate = frame.loc[mapping["candidate_id"]]
        neighbors = frame.loc[mapping["h_local_ids"]]
        assert len(mapping["h_local_ids"]) == len(set(mapping["h_local_ids"])) == 8
        assert set(neighbors.task_family) == {candidate.task_family}
        assert mapping["task_family"] == candidate.task_family


def test_oracle_precedes_learned_policy_and_features_are_fail_closed() -> None:
    oracle = read_yaml("ORACLE_ENDPOINT.yaml")
    learned = read_yaml("LEARNED_POLICY_GATE.yaml")
    assert oracle["practical_margin_nats_per_answer_token"] == 0.002
    assert oracle["global_eta_harmful_rate_tolerance"] == 0.02
    assert learned["training_cohort"] == "development_only"
    assert learned["evaluation_cohort"] == "sealed_replication_only"
    assert {
        "direct_utility",
        "ground_truth_loss",
        "answer_label_teacher_correctness",
        "future_post_update_loss",
        "ground_truth_success_gradient_alignment",
    } <= set(learned["prohibited_features"])


def test_premeasurement_freeze_matches_protocol_identity() -> None:
    freeze = json.loads((ART / "frozen/PREMEASUREMENT_FREEZE.json").read_text())
    assert freeze["protocol_id"] == identity()["protocol_id"]
    assert freeze["bridge_states"] == STATE_IDS
    assert freeze["etas"] == ETAS
    assert freeze["protected_data_accessed"] is False


def test_global_eta_selection_uses_development_statistics_only() -> None:
    rows = []
    for eta in ETAS:
        for state in STATE_IDS:
            for candidate in ("a", "b"):
                rows.append(
                    {
                        "eta_requested": eta,
                        "state_id": state,
                        "candidate_id": candidate,
                        "utility_local": eta,
                    }
                )
    selected, statistics = select_global_eta(pd.DataFrame(rows), 0.02)
    assert selected == 0.04
    assert all(item["qualifies"] for item in statistics)
