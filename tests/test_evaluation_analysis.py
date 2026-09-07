from __future__ import annotations

import pandas as pd

from vlmforge.analysis import _holm, _mcnemar
from vlmforge.evaluation import _correct, _rank


def test_selection_rank_is_deterministic_and_namespaced() -> None:
    assert _rank(7, "a", "x") == _rank(7, "a", "x")
    assert _rank(7, "a", "x") != _rank(7, "b", "x")


def test_frozen_multiple_choice_parser_accepts_label_or_exact_text() -> None:
    assert _correct("ANSWER: B", "B", ["alpha", "beta", "gamma"])[1]
    assert _correct("beta", "B", ["alpha", "beta", "gamma"])[1]
    assert not _correct("gamma", "B", ["alpha", "beta", "gamma"])[1]


def test_holm_is_monotone_in_sorted_order() -> None:
    adjusted = _holm({"a": 0.01, "b": 0.03, "c": 0.2})
    assert adjusted == {"a": 0.03, "b": 0.06, "c": 0.2}


def test_mcnemar_counts_transitions() -> None:
    frame = pd.DataFrame(
        {
            "M3_correct": [False, True, True, False],
            "M7_correct": [True, False, True, False],
        }
    )
    result = _mcnemar(frame)
    assert result["corrected"] == 1
    assert result["regressed"] == 1
    assert result["pvalue"] == 1.0
