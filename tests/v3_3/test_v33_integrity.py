from __future__ import annotations

import random
from typing import Any

import pytest

from vlmforge.data import FAMILIES
from vlmforge.io import canonical_sha256
from vlmforge.v33.data import eligible, example, image_signature
from vlmforge.v33.utility import validate_prefix


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_deterministic_semantic_generator(family: str, difficulty: str) -> None:
    image, q, a, meta = example(family, difficulty, 0, random.Random(33033))
    image2, q2, a2, meta2 = example(family, difficulty, 0, random.Random(33033))
    assert image.tobytes() == image2.tobytes()
    assert (q, a, meta) == (q2, a2, meta2)
    assert q and a
    if family == "counting":
        truth = {
            "easy": meta["red"],
            "medium": meta["red"] + meta["blue"] + meta["yellow"],
            "hard": meta["red"] - meta["blue"],
        }
        assert a == str(truth[difficulty])
    if family == "transformations":
        truth = {"easy": -meta["x"], "medium": -meta["y"], "hard": meta["y"]}
        assert a == str(truth[difficulty])


def test_neighborhood_rejects_self_semantics_answers_and_near_images() -> None:
    image, _, _, _ = example("geometry", "easy", 0, random.Random(33033))
    row: dict[str, Any] = {
        "example_id": "a",
        "semantic_hash": "s",
        "image_sha256": "h",
        "answer": "5",
    }
    other = {**row, "example_id": "b", "semantic_hash": "s2", "image_sha256": "h2", "answer": "6"}
    signatures = {"a": image_signature(image), "b": image_signature(image)}
    assert not eligible(row, other, signatures)
    assert not eligible(row, row, signatures)
    assert not eligible(row, {**other, "answer": "5"}, signatures)
    assert not eligible(row, {**other, "semantic_hash": "s"}, signatures)


def test_resume_prefix_rejects_mutation_reordering_and_wrong_base() -> None:
    mapping = [
        {"candidate_id": "a", "neighborhood_hash": "n"},
        {"candidate_id": "b", "neighborhood_hash": "m"},
    ]
    records: list[dict[str, Any]] = []
    for item in mapping:
        record = {
            **item,
            "base_adapter_hash": "base",
            "protocol_id": "p",
            "previous_record_hash": records[-1]["record_hash"] if records else "GENESIS",
            "utility": 0.125,
        }
        record["record_hash"] = canonical_sha256(record)
        records.append(record)
    validate_prefix(records[:1], mapping, "base", "p")
    validate_prefix(records, mapping, "base", "p")
    with pytest.raises(RuntimeError):
        validate_prefix(list(reversed(records)), mapping, "base", "p")
    with pytest.raises(RuntimeError):
        validate_prefix(records, mapping, "different_base", "p")
    with pytest.raises(RuntimeError):
        validate_prefix([{**records[0], "utility": 0.2}], mapping, "base", "p")
