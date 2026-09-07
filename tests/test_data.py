import random

from vlmforge.data import FAMILIES, _make_example


def test_all_families_generate_machine_verifiable_answers() -> None:
    rng = random.Random(1)
    for family in FAMILIES:
        image, question, answer, answer_type, metadata = _make_example(family, rng)
        assert image.size == (384, 384)
        assert question and answer and answer_type and metadata
