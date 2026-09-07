from __future__ import annotations

from vlmforge.data import FAMILIES
from vlmforge.v32.data import _difficulty, _example, _rng


def test_difficulty_schedule_boundaries() -> None:
    schedule = {"easy": 0.2, "medium": 0.4, "hard": 0.4}
    values = [_difficulty(index, 10, schedule) for index in range(10)]
    assert values == [
        "easy",
        "easy",
        "medium",
        "medium",
        "medium",
        "medium",
        "hard",
        "hard",
        "hard",
        "hard",
    ]


def test_example_generation_is_deterministic_and_machine_verifiable() -> None:
    for family in FAMILIES:
        for difficulty in ("easy", "medium", "hard"):
            first = _example(family, difficulty, _rng(32032, "test", family, 7))
            second = _example(family, difficulty, _rng(32032, "test", family, 7))
            assert first[1:] == second[1:]
            assert first[0].tobytes() == second[0].tobytes()
            assert first[1]
            assert first[2]
            assert first[3] in {"integer", "label", "string"}
            assert first[4]
