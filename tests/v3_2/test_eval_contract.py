from __future__ import annotations

import math

import pytest

from vlmforge.v32.eval_contract import choose, render_prompt


def test_render_prompt_labels_every_option_without_answer_metadata() -> None:
    prompt = render_prompt("Question?", ["alpha", "beta", "gamma"], "ABC")
    assert "A. alpha" in prompt
    assert "B. beta" in prompt
    assert "C. gamma" in prompt
    assert "correct_index" not in prompt
    assert "answer_key" not in prompt


def test_choose_uses_highest_score_and_records_exact_tie() -> None:
    assert choose([-2.0, -0.5, -1.0]) == (1, False)
    assert choose([-0.5, -0.5, -1.0]) == (0, True)


@pytest.mark.parametrize("scores", [[1.0], [0.0, math.nan], [0.0, math.inf]])
def test_choose_fails_closed_on_invalid_scores(scores: list[float]) -> None:
    with pytest.raises(ValueError):
        choose(scores)


def test_render_prompt_fails_closed_on_invalid_option_count() -> None:
    with pytest.raises(ValueError):
        render_prompt("Question?", ["only"], "ABC")
