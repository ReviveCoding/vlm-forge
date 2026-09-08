# mypy: disable-error-code=import-untyped

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from vlmforge.v33_analysis.constants import MATERIAL


def material_state(value: float, threshold: float = MATERIAL) -> str:
    if value >= threshold:
        return "positive"
    if value <= -threshold:
        return "harmful"
    return "neutral"


def sign_value(value: float) -> int:
    return int(np.sign(value))


def ranked(values: pd.Series) -> pd.Series:
    """Rank one is the largest utility; ties receive average ranks."""
    return values.rank(method="average", ascending=False)


def safe_spearman(x: Iterable[float], y: Iterable[float]) -> tuple[float | None, float | None]:
    result = stats.spearmanr(list(x), list(y))
    rho, p = float(result.statistic), float(result.pvalue)
    return (rho if math.isfinite(rho) else None, p if math.isfinite(p) else None)


def safe_kendall(x: Iterable[float], y: Iterable[float]) -> tuple[float | None, float | None]:
    result = stats.kendalltau(list(x), list(y), variant="b")
    tau, p = float(result.statistic), float(result.pvalue)
    return (tau if math.isfinite(tau) else None, p if math.isfinite(p) else None)


def transition_counts(frame: pd.DataFrame, threshold: float = MATERIAL) -> dict[str, int]:
    small = frame["u_small"].map(lambda x: material_state(float(x), threshold))
    reference = frame["u_reference"].map(lambda x: material_state(float(x), threshold))
    states = ["positive", "neutral", "harmful"]
    return {
        f"{source}_to_{target}": int(((small == source) & (reference == target)).sum())
        for source in states
        for target in states
    }


def selection_metrics(frame: pd.DataFrame, fraction: float, top: bool) -> dict[str, Any]:
    n = max(1, int(math.ceil(len(frame) * fraction)))
    ascending = not top
    small = set(
        frame.sort_values(["u_small", "candidate_id"], ascending=[ascending, True])
        .head(n)
        .candidate_id
    )
    reference_frame = frame.sort_values(
        ["u_reference", "candidate_id"], ascending=[ascending, True]
    ).head(n)
    reference = set(reference_frame.candidate_id)
    intersection = small & reference
    selected = frame[frame.candidate_id.isin(small)]
    union = small | reference
    return {
        "fraction": fraction,
        "direction": "top" if top else "bottom",
        "selected_n": n,
        "jaccard": len(intersection) / len(union),
        "precision": len(intersection) / len(small),
        "recall": len(intersection) / len(reference),
        "mean_reference_utility": float(selected.u_reference.mean()),
        "harmful_material_rate": float((selected.u_reference <= -MATERIAL).mean()),
        "positive_material_rate": float((selected.u_reference >= MATERIAL).mean()),
    }


def top_overlap(frame: pd.DataFrame, fraction: float, top: bool = True) -> float:
    return float(selection_metrics(frame, fraction, top)["jaccard"])


def slice_metrics(
    frame: pd.DataFrame, label: str, rng: np.random.Generator | None = None
) -> dict[str, Any]:
    n = len(frame)
    rho, rho_p = safe_spearman(frame.u_small, frame.u_reference) if n >= 2 else (None, None)
    tau, tau_p = safe_kendall(frame.u_small, frame.u_reference) if n >= 2 else (None, None)
    transitions = transition_counts(frame)
    state = frame.u_reference.map(material_state)
    level = "FULL" if n >= 20 else "LOW_N" if n >= 10 else "DISTRIBUTION_ONLY"
    result: dict[str, Any] = {
        "slice": label,
        "n": n,
        "interpretation_level": level,
        "mean_u_reference": float(frame.u_reference.mean()) if n else None,
        "median_u_reference": float(frame.u_reference.median()) if n else None,
        "std_u_reference": float(frame.u_reference.std(ddof=1)) if n > 1 else None,
        "iqr_u_reference": float(
            frame.u_reference.quantile(0.75) - frame.u_reference.quantile(0.25)
        )
        if n
        else None,
        "positive_count": int((state == "positive").sum()),
        "positive_rate": float((state == "positive").mean()) if n else None,
        "harmful_count": int((state == "harmful").sum()),
        "harmful_rate": float((state == "harmful").mean()) if n else None,
        "neutral_count": int((state == "neutral").sum()),
        "neutral_rate": float((state == "neutral").mean()) if n else None,
        "spearman": rho if n >= 10 else None,
        "spearman_raw_p": rho_p if n >= 10 else None,
        "kendall_tau_b": tau if n >= 10 else None,
        "kendall_raw_p": tau_p if n >= 10 else None,
        "sign_agreement": float((np.sign(frame.u_small) == np.sign(frame.u_reference)).mean())
        if n
        else None,
        "mean_absolute_rank_shift": float(frame.absolute_rank_shift.mean()) if n else None,
        "median_absolute_rank_shift": float(frame.absolute_rank_shift.median()) if n else None,
        "top_10_jaccard": top_overlap(frame, 0.10, True) if n >= 10 else None,
        "top_25_jaccard": top_overlap(frame, 0.25, True) if n >= 10 else None,
        "bottom_10_jaccard": top_overlap(frame, 0.10, False) if n >= 10 else None,
        "bottom_25_jaccard": top_overlap(frame, 0.25, False) if n >= 10 else None,
        **transitions,
    }
    if n >= 20 and rng is not None:
        values: list[float] = []
        x, y = frame.u_small.to_numpy(), frame.u_reference.to_numpy()
        for _ in range(5000):
            idx = rng.integers(0, n, n)
            value, _ = safe_spearman(x[idx], y[idx])
            if value is not None:
                values.append(value)
        result["spearman_bootstrap_low"] = float(np.quantile(values, 0.025)) if values else None
        result["spearman_bootstrap_high"] = float(np.quantile(values, 0.975)) if values else None
        result["bootstrap_iterations_valid"] = len(values)
    else:
        result["spearman_bootstrap_low"] = None
        result["spearman_bootstrap_high"] = None
        result["bootstrap_iterations_valid"] = 0
    return result


def curvature(u_small: pd.Series, u_reference: pd.Series, epsilon: float = 1e-12) -> pd.DataFrame:
    e = 0.01
    u1, u2 = u_small.astype(float), u_reference.astype(float)
    residual = u2 - 2 * u1
    same_sign = (np.sign(u1) == np.sign(u2)) & (u1.abs() > epsilon) & (u2.abs() > epsilon)
    elasticity = pd.Series(np.nan, index=u1.index)
    elasticity.loc[same_sign] = np.log((u2.loc[same_sign] / u1.loc[same_sign]).abs()) / np.log(2)
    return pd.DataFrame(
        {
            "linear_coefficient_a": (4 * u1 - u2) / (2 * e),
            "quadratic_coefficient_b": (u2 - 2 * u1) / (2 * e**2),
            "linear_prediction_at_2e": 2 * u1,
            "curvature_residual": residual,
            "nonlinearity_index": residual.abs() / ((2 * u1).abs() + epsilon),
            "normalized_rate_small": u1 / e,
            "normalized_rate_reference": u2 / (2 * e),
            "rate_change": u2 / (2 * e) - u1 / e,
            "elasticity": elasticity,
            "elasticity_defined": same_sign,
        }
    )


def adjust_pvalues(values: list[float], method: str) -> list[float]:
    if not values:
        return []
    return [float(x) for x in multipletests(values, method=method)[1]]


def standardized_effect(a: pd.Series, b: pd.Series) -> float | None:
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = math.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    )
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else None


def exact_leave_one_out_spearman(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the exact candidate influence on the full-sample Spearman statistic."""
    full, _ = safe_spearman(frame["u_small"], frame["u_reference"])
    if full is None:
        raise ValueError("Full-sample Spearman is undefined")
    rows: list[dict[str, Any]] = []
    for index, row in frame.iterrows():
        remainder = frame.drop(index)
        rho, _ = safe_spearman(remainder["u_small"], remainder["u_reference"])
        if rho is None:
            raise ValueError(f"Leave-one-out Spearman is undefined for {row['candidate_id']}")
        delta = rho - full
        rows.append(
            {
                "candidate_id": row["candidate_id"],
                "rho_without_i": rho,
                "delta_rho_i": delta,
                "absolute_influence": abs(delta),
            }
        )
    return pd.DataFrame(rows).sort_values("absolute_influence", ascending=False)
