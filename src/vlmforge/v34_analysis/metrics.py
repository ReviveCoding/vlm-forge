# mypy: disable-error-code=import-untyped
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from vlmforge.v34_analysis.constants import DELTA_CURVE, MATERIAL


def material_label(value: float) -> str:
    if value >= MATERIAL:
        return "positive"
    if value <= -MATERIAL:
        return "harmful"
    return "neutral"


def safe_spearman(x: Iterable[float], y: Iterable[float]) -> tuple[float | None, float | None]:
    result = stats.spearmanr(list(x), list(y))
    rho, p = float(result.statistic), float(result.pvalue)
    return (rho if math.isfinite(rho) else None, p if math.isfinite(p) else None)


def safe_kendall(x: Iterable[float], y: Iterable[float]) -> tuple[float | None, float | None]:
    result = stats.kendalltau(list(x), list(y), variant="b")
    tau, p = float(result.statistic), float(result.pvalue)
    return (tau if math.isfinite(tau) else None, p if math.isfinite(p) else None)


def ccc(x: Sequence[float], y: Sequence[float]) -> float | None:
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) < 2:
        return None
    cov = float(np.cov(a, b, ddof=1)[0, 1])
    denominator = float(a.var(ddof=1) + b.var(ddof=1) + (a.mean() - b.mean()) ** 2)
    return float(2 * cov / denominator) if denominator > 0 else None


def kendall_w(matrix: npt.NDArray[np.float64]) -> float | None:
    """Tie-corrected Kendall's W; rows are objects and columns are raters."""
    values = np.asarray(matrix, dtype=float)
    n, m = values.shape
    if n < 2 or m < 2:
        return None
    ranks = np.column_stack([stats.rankdata(values[:, j], method="average") for j in range(m)])
    rank_sums = ranks.sum(axis=1)
    s = float(((rank_sums - rank_sums.mean()) ** 2).sum())
    tie_sum = 0.0
    for j in range(m):
        _, counts = np.unique(values[:, j], return_counts=True)
        tie_sum += float(sum(c**3 - c for c in counts if c > 1))
    denominator = m**2 * (n**3 - n) - m * tie_sum
    return float(12 * s / denominator) if denominator > 0 else None


def icc(values: npt.NDArray[np.float64], agreement: bool) -> float | None:
    """McGraw-Wong ICC(A,1) or ICC(C,1) for complete balanced data."""
    x = np.asarray(values, dtype=float)
    n, k = x.shape
    if n < 2 or k < 2:
        return None
    grand = x.mean()
    ms_rows = k * float(((x.mean(axis=1) - grand) ** 2).sum()) / (n - 1)
    ms_cols = n * float(((x.mean(axis=0) - grand) ** 2).sum()) / (k - 1)
    residual = x - x.mean(axis=1)[:, None] - x.mean(axis=0)[None, :] + grand
    ms_error = float((residual**2).sum()) / ((n - 1) * (k - 1))
    if agreement:
        denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    else:
        denominator = ms_rows + (k - 1) * ms_error
    return float((ms_rows - ms_error) / denominator) if denominator != 0 else None


def curve_shape(values: Sequence[float], delta: float = DELTA_CURVE) -> str:
    differences = np.diff(np.asarray(values, dtype=float))
    signs = np.where(differences > delta, 1, np.where(differences < -delta, -1, 0))
    nonzero = signs[signs != 0]
    if len(nonzero) == 0:
        return "FLAT"
    if np.all(nonzero > 0):
        return "MONOTONE_INCREASING"
    if np.all(nonzero < 0):
        return "MONOTONE_DECREASING"
    changes = np.diff(nonzero)
    if np.all(changes <= 0) and nonzero[0] > 0 and nonzero[-1] < 0:
        return "PEAKED"
    if np.all(changes >= 0) and nonzero[0] < 0 and nonzero[-1] > 0:
        return "VALLEY"
    return "COMPLEX_NONMONOTONIC"


def best_eta(etas: Sequence[float], values: Sequence[float]) -> float:
    maximum = max(values)
    return min(float(eta) for eta, value in zip(etas, values, strict=True) if value == maximum)


def practical_eta_set(
    etas: Sequence[float], values: Sequence[float], tolerance: float = MATERIAL
) -> tuple[float, ...]:
    maximum = max(values)
    return tuple(float(e) for e, v in zip(etas, values, strict=True) if maximum - v <= tolerance)


def rollout_metrics(left: Sequence[int], right: Sequence[int]) -> dict[str, float | bool]:
    a, b = list(left), list(right)
    matcher = SequenceMatcher(a=a, b=b, autojunk=False)
    edit_similarity = float(matcher.ratio())
    prefix = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        prefix += 1
    union = set(a) | set(b)
    return {
        "exact_equal": a == b,
        "length_difference": float(abs(len(a) - len(b))),
        "edit_similarity": edit_similarity,
        "lcp_fraction": float(prefix / max(len(a), len(b), 1)),
        "token_set_jaccard": float(len(set(a) & set(b)) / len(union)) if union else 1.0,
        "first_token_agreement": float(bool(a and b and a[0] == b[0])),
    }


def adjust_pvalues(values: Sequence[float], method: str) -> list[float]:
    return [float(x) for x in multipletests(list(values), method=method)[1]] if values else []


def standardized_mean_difference(a: Iterable[float], b: Iterable[float]) -> float | None:
    x, y = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    if len(x) < 2 or len(y) < 2:
        return None
    pooled = math.sqrt(
        ((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2)
    )
    return float((x.mean() - y.mean()) / pooled) if pooled > 0 else None


def pair_metrics(left: pd.Series, right: pd.Series) -> dict[str, Any]:
    x, y = left.to_numpy(float), right.to_numpy(float)
    rho, rho_p = safe_spearman(x, y)
    tau, tau_p = safe_kendall(x, y)
    pearson = stats.pearsonr(x, y) if len(x) >= 2 else None
    diff = x - y
    result: dict[str, Any] = {
        "n": len(x),
        "spearman": rho,
        "spearman_raw_p": rho_p,
        "kendall_tau_b": tau,
        "kendall_raw_p": tau_p,
        "pearson": float(pearson.statistic) if pearson else None,
        "pearson_raw_p": float(pearson.pvalue) if pearson else None,
        "ccc": ccc(x.tolist(), y.tolist()),
        "raw_sign_agreement": float(np.mean(np.sign(x) == np.sign(y))),
        "material_agreement": float(
            np.mean([material_label(v) == material_label(w) for v, w in zip(x, y, strict=True)])
        ),
        "mae": float(np.mean(np.abs(diff))),
        "median_absolute_difference": float(np.median(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mean_difference": float(diff.mean()),
        "sd_difference": float(diff.std(ddof=1)),
    }
    result["loa_low"] = result["mean_difference"] - 1.96 * result["sd_difference"]
    result["loa_high"] = result["mean_difference"] + 1.96 * result["sd_difference"]
    for fraction in (0.10, 0.25):
        count = max(1, math.ceil(len(x) * fraction))
        for direction, ascending in (("top", False), ("bottom", True)):
            li = set(np.argsort(x)[:count] if ascending else np.argsort(-x)[:count])
            ri = set(np.argsort(y)[:count] if ascending else np.argsort(-y)[:count])
            result[f"{direction}_{int(fraction * 100)}_overlap"] = len(li & ri) / count
    return result
