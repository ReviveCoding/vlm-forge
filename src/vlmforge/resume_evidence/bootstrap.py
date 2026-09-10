from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from vlmforge.resume_evidence import SEED

FloatArray = npt.NDArray[np.float64]


def block_indices(
    blocks: npt.NDArray[np.str_], iterations: int, seed: int = SEED
) -> list[FloatArray]:
    unique = np.unique(blocks)
    lookup = {block: np.flatnonzero(blocks == block) for block in unique}
    rng = np.random.default_rng(seed)
    output: list[FloatArray] = []
    for _ in range(iterations):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        output.append(np.concatenate([lookup[block] for block in chosen]).astype(float))
    return output


def candidate_bootstrap(
    candidate_ids: npt.NDArray[np.str_],
    statistic: Callable[[npt.NDArray[np.int64]], float],
    iterations: int = 10_000,
    seed: int = SEED,
) -> FloatArray:
    unique = np.unique(candidate_ids)
    lookup = {candidate: np.flatnonzero(candidate_ids == candidate) for candidate in unique}
    rng = np.random.default_rng(seed)
    values = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([lookup[candidate] for candidate in chosen])
        values[iteration] = statistic(index)
    return values


def stratified_candidate_bootstrap(
    y: FloatArray,
    statistic: Callable[[npt.NDArray[np.int64]], float],
    iterations: int = 20_000,
    seed: int = SEED,
) -> FloatArray:
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("Stratified classifier bootstrap requires two classes")
    members = [np.flatnonzero(y == value) for value in classes]
    rng = np.random.default_rng(seed)
    output = np.empty(iterations, dtype=float)
    for iteration in range(iterations):
        index = np.concatenate([rng.choice(group, len(group), replace=True) for group in members])
        output[iteration] = statistic(index)
    return output
