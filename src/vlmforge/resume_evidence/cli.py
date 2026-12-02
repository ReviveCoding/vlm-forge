# ruff: noqa: B023, E501, E731
# mypy: ignore-errors
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from vlmforge.resume_evidence import SEED
from vlmforge.resume_evidence.baselines import PredictionBundle, all_bundles
from vlmforge.resume_evidence.bootstrap import candidate_bootstrap, stratified_candidate_bootstrap
from vlmforge.resume_evidence.calibration import apply_platt, calibration_summary, fit_platt
from vlmforge.resume_evidence.claim_audit import validate_claims
from vlmforge.resume_evidence.io import (
    load_sources,
    read_json,
    repository_root,
    source_manifest,
    validate_source_counts,
    verify_frozen_science,
)
from vlmforge.resume_evidence.metrics import (
    classification_metrics,
    percentile_ci,
    regression_metrics,
    safe_spearman,
)
from vlmforge.resume_evidence.operating_points import (
    operating_metrics,
    select_threshold,
    topk_metrics,
)
from vlmforge.resume_evidence.reports import write_reports

matplotlib.use("Agg")

ITERATIONS = 10_000
PREDICTIVE_ITERATIONS = 20_000


def _classification_value(metric: str, y: np.ndarray, probability: np.ndarray) -> float:
    label = probability >= 0.5
    if metric == "auroc":
        return float(roc_auc_score(y, probability))
    if metric == "auprc":
        return float(average_precision_score(y, probability))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y, label))
    if metric == "precision":
        return float(precision_score(y, label, zero_division=0))
    if metric == "recall":
        return float(recall_score(y, label, zero_division=0))
    if metric == "f1":
        return float(f1_score(y, label, zero_division=0))
    raise ValueError(metric)


def _regression_value(metric: str, y: np.ndarray, prediction: np.ndarray) -> float:
    if metric == "r2":
        return float(r2_score(y, prediction))
    if metric == "spearman":
        return safe_spearman(y, prediction)
    if metric == "mae":
        return float(mean_absolute_error(y, prediction))
    if metric == "rmse":
        return float(np.sqrt(mean_squared_error(y, prediction)))
    raise ValueError(metric)


def _operating_value(
    metric: str, y: np.ndarray, probability: np.ndarray, threshold: float
) -> float:
    label = probability >= threshold
    prevalence = float(y.mean())
    tp = float(np.sum(label & (y == 1)))
    fp = float(np.sum(label & (y == 0)))
    tn = float(np.sum(~label & (y == 0)))
    fn = float(np.sum(~label & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else math.nan
    values = {
        "flagged_rate": float(label.mean()),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fpr": 1 - specificity,
        "fnr": 1 - recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "balanced_accuracy": (recall + specificity) / 2,
        "lift": precision / prevalence if prevalence else math.nan,
    }
    return values[metric]


def _paths() -> tuple[Path, Path, Path]:
    root = repository_root()
    tables = root / "artifacts/resume-evidence/tables"
    figures = root / "artifacts/resume-evidence/figures"
    reports = root / "reports/resume-evidence"
    for path in (tables, figures, reports):
        path.mkdir(parents=True, exist_ok=True)
    return tables, figures, reports


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def _cp04(cell: pd.DataFrame, frozen: dict[str, Any]) -> pd.DataFrame:
    dev = cell[cell["cohort"] == "development"]
    pivot = dev.pivot(
        index="candidate_id", columns=["state_id", "eta_requested"], values="utility_local"
    ).sort_index()
    candidates = pivot.index.to_numpy(dtype=str)
    task_by_candidate = (
        dev.drop_duplicates("candidate_id")
        .set_index("candidate_id")["task_family"]
        .loc[pivot.index]
    )
    states = sorted(dev["state_id"].unique())
    etas = sorted(float(value) for value in dev["eta_requested"].unique())

    def calculate(index: np.ndarray) -> dict[str, float]:
        nine_rho: list[float] = []
        nine_sign: list[float] = []
        pooled: list[float] = []
        for left, right in zip(etas[:-1], etas[1:], strict=True):
            left_values, right_values = [], []
            for state in states:
                x = pivot[(state, left)].to_numpy()[index]
                y = pivot[(state, right)].to_numpy()[index]
                nine_rho.append(safe_spearman(x, y))
                nine_sign.append(float(np.mean(np.sign(x) == np.sign(y))))
                left_values.append(x)
                right_values.append(y)
            pooled.append(safe_spearman(np.concatenate(left_values), np.concatenate(right_values)))
        result = {
            "median_adjacent_spearman": float(np.nanmedian(nine_rho)),
            "minimum_pooled_adjacent_spearman": float(np.nanmin(pooled)),
            "median_sign_agreement": float(np.nanmedian(nine_sign)),
        }
        sampled_tasks = task_by_candidate.to_numpy()[index]
        for task in sorted(task_by_candidate.unique()):
            local = index[sampled_tasks == task]
            task_rho = []
            for state in states:
                for left, right in zip(etas[:-1], etas[1:], strict=True):
                    task_rho.append(
                        safe_spearman(
                            pivot[(state, left)].to_numpy()[local],
                            pivot[(state, right)].to_numpy()[local],
                        )
                    )
            result[f"task_{task}"] = float(np.nanmedian(task_rho))
        return result

    observed = calculate(np.arange(len(candidates)))
    expected = frozen["metrics"]
    checks = {
        "median_adjacent_spearman": expected["median_nine_state_adjacent_spearman"],
        "minimum_pooled_adjacent_spearman": expected["minimum_pooled_adjacent_spearman"],
        "median_sign_agreement": expected["median_nine_adjacent_sign_agreement"],
        **{
            f"task_{task}": value
            for task, value in expected["task_median_adjacent_spearman"].items()
        },
    }
    for name, estimate in checks.items():
        if not np.isclose(observed[name], estimate, atol=1e-12):
            raise RuntimeError(
                f"CP04 reconstruction mismatch for {name}: {observed[name]} != {estimate}"
            )

    rng = np.random.default_rng(SEED)
    draws = {name: np.empty(ITERATIONS, dtype=float) for name in observed}
    for iteration in range(ITERATIONS):
        result = calculate(rng.integers(0, len(candidates), len(candidates)))
        for name, value in result.items():
            draws[name][iteration] = value
    rows: list[dict[str, Any]] = []
    definitions = {
        "median_adjacent_spearman": ("median nine adjacent-eta Spearman", ">=0.45"),
        "minimum_pooled_adjacent_spearman": ("minimum pooled adjacent-eta Spearman", ">=0.30"),
        "median_sign_agreement": ("median adjacent-eta sign agreement", ">=0.75"),
    }
    for key, (metric, threshold) in definitions.items():
        low, high = percentile_ci(draws[key])
        rows.append(
            {
                "scope": "overall",
                "metric": metric,
                "N_candidates": 192,
                "interventions": 2304,
                "states": 3,
                "eta_values": 4,
                "tasks": 8,
                "estimate": checks[key],
                "ci_method": "candidate-block percentile bootstrap",
                "ci_low": low,
                "ci_high": high,
                "bootstrap_iterations": ITERATIONS,
                "threshold_or_check": threshold,
                "status": "PASS",
            }
        )
    for task, estimate in expected["task_median_adjacent_spearman"].items():
        low, high = percentile_ci(draws[f"task_{task}"])
        rows.append(
            {
                "scope": task,
                "metric": "task median adjacent-eta Spearman",
                "N_candidates": expected["valid_candidates_by_task"][task],
                "interventions": 288,
                "states": 3,
                "eta_values": 4,
                "tasks": 1,
                "estimate": estimate,
                "ci_method": "candidate-block percentile bootstrap",
                "ci_low": low,
                "ci_high": high,
                "bootstrap_iterations": ITERATIONS,
                "threshold_or_check": ">=0.10; >=6/8 tasks >=0.45",
                "status": "PASS",
            }
        )
    return pd.DataFrame(rows)


def _cp05(frozen: dict[str, Any]) -> pd.DataFrame:
    metrics = frozen["metrics"]
    return pd.DataFrame(
        [
            ["median cross-state Spearman", metrics["median_cross_state_spearman"], 0.50, "FAIL"],
            ["minimum cross-state Spearman", metrics["minimum_cross_state_spearman"], 0.20, "FAIL"],
            ["regime agreement", metrics["regime_label_agreement"], 0.60, "FAIL"],
            [
                "median cross-state sign agreement",
                metrics["median_cross_state_sign_agreement"],
                0.65,
                "PASS",
            ],
        ],
        columns=["metric", "estimate", "threshold", "status"],
    ).assign(
        phase="V34-CP05",
        terminal_context="COMPLETE_ITERATE_NEW_PROTOCOL / CP05 FAIL",
        downstream_uc_opd_efficacy_tested=False,
    )


def _anova_shares(values: np.ndarray) -> tuple[float, float]:
    grand = values.mean()
    candidate_mean = values.mean(axis=(1, 2))
    state_mean = values.mean(axis=(0, 2))
    cs = values.mean(axis=2) - candidate_mean[:, None] - state_mean[None, :] + grand
    total = float(np.sum((values - grand) ** 2))
    cs_share = float(values.shape[2] * np.sum(cs**2) / total)
    state_share = float(
        values.shape[0] * values.shape[2] * np.sum((state_mean - grand) ** 2) / total
    )
    return cs_share, state_share


def _variance_ci(cell: pd.DataFrame) -> pd.DataFrame:
    pivot = cell.pivot(
        index="candidate_id", columns=["state_id", "eta_requested"], values="utility_local"
    ).sort_index()
    values = pivot.to_numpy().reshape(len(pivot), 3, 4)
    observed = _anova_shares(values)
    rng = np.random.default_rng(SEED)
    draws = np.empty((ITERATIONS, 2), dtype=float)
    for iteration in range(ITERATIONS):
        draws[iteration] = _anova_shares(values[rng.integers(0, len(values), len(values))])
    rows = []
    for position, term in enumerate(("candidate_x_state", "state")):
        low, high = percentile_ci(draws[:, position])
        rows.append(
            {
                "term": term,
                "estimate": observed[position],
                "ci_method": "candidate-block percentile bootstrap",
                "ci_low": low,
                "ci_high": high,
                "N_candidates": len(values),
                "bootstrap_iterations": ITERATIONS,
            }
        )
    ratio = draws[:, 0] / draws[:, 1]
    low, high = percentile_ci(ratio)
    rows.append(
        {
            "term": "candidate_x_state_to_state_ratio",
            "estimate": observed[0] / observed[1],
            "ci_method": "candidate-block percentile bootstrap (unstable ratio sensitivity)",
            "ci_low": low,
            "ci_high": high,
            "N_candidates": len(values),
            "bootstrap_iterations": ITERATIONS,
        }
    )
    return pd.DataFrame(rows)


def _rollout_ci(rollout: pd.DataFrame) -> pd.DataFrame:
    rep = rollout[rollout["cohort"] == "sealed_replication"].reset_index(drop=True)
    same = rep[rep["rollout_relation"] == "EXACT_SAME_ROLLOUT"]["curve_utility_mae"]
    different = rep[rep["rollout_relation"] == "DIFFERENT"]["curve_utility_mae"]

    values = rep["curve_utility_mae"].to_numpy(dtype=float, na_value=np.nan)
    same_mask = rep["rollout_relation"].eq("EXACT_SAME_ROLLOUT").fillna(False).to_numpy(dtype=bool)
    different_mask = rep["rollout_relation"].eq("DIFFERENT").fillna(False).to_numpy(dtype=bool)

    def statistic(index: np.ndarray) -> float:
        sampled = values[index]
        first = sampled[same_mask[index]]
        second = sampled[different_mask[index]]
        if not len(first) or not len(second):
            return float("nan")
        return float(np.nanmean(first) - np.nanmean(second))

    draws = candidate_bootstrap(
        rep["candidate_id"].to_numpy(dtype=str), statistic, iterations=ITERATIONS
    )
    low, high = percentile_ci(draws)
    return pd.DataFrame(
        [
            {
                "cohort": "archived/retrospective replication cohort",
                "exact_same_rollout_mae": float(same.mean()),
                "different_rollout_mae": float(different.mean()),
                "same_minus_different_mae": float(same.mean() - different.mean()),
                "ci_method": "candidate-block percentile bootstrap",
                "ci_low": low,
                "ci_high": high,
                "bootstrap_iterations": ITERATIONS,
            }
        ]
    )


def _metric_tables(
    bundles: dict[str, PredictionBundle],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows, baseline_rows, delta_rows = [], [], []
    for target, bundle in bundles.items():
        metric_function = classification_metrics if bundle.classification else regression_metrics
        full = bundle.rep_predictions["full_model"]
        observed = metric_function(bundle.rep_y, full)
        metrics = (
            ["auroc", "auprc", "balanced_accuracy", "precision", "recall", "f1"]
            if bundle.classification
            else ["r2", "spearman", "mae", "rmse"]
        )
        for offset, metric in enumerate(metrics):
            value_function = _classification_value if bundle.classification else _regression_value

            def function(index: np.ndarray, metric: str = metric) -> float:
                return value_function(metric, bundle.rep_y[index], full[index])

            if bundle.classification:
                draws = stratified_candidate_bootstrap(
                    bundle.rep_y,
                    function,
                    iterations=PREDICTIVE_ITERATIONS,
                    seed=SEED + offset,
                )
            else:
                draws = candidate_bootstrap(
                    bundle.rep_ids,
                    function,
                    iterations=ITERATIONS,
                    seed=SEED + offset,
                )
            low, high = percentile_ci(draws)
            metric_rows.append(
                {
                    "target": target,
                    "metric": metric,
                    "estimate": observed[metric],
                    "ci_method": (
                        "stratified candidate percentile bootstrap"
                        if bundle.classification
                        else "candidate-block percentile bootstrap"
                    ),
                    "ci_low": low,
                    "ci_high": high,
                    "valid_resamples": int(np.isfinite(draws).sum()),
                    "N_candidates": int(len(np.unique(bundle.rep_ids))),
                    "N_rows": len(bundle.rep_y),
                    "cohort": "archived/retrospective replication cohort",
                }
            )
        primary = "auroc" if bundle.classification else "r2"
        dev_scores = {
            name: metric_function(bundle.dev_y, prediction)[primary]
            for name, prediction in bundle.dev_predictions.items()
            if name != "full_model"
        }
        predefined_strongest = max(dev_scores, key=dev_scores.get)
        for name, prediction in bundle.rep_predictions.items():
            result = metric_function(bundle.rep_y, prediction)
            baseline_rows.append(
                {
                    "target": target,
                    "model_or_baseline": name,
                    "development_selected_best_single_feature": bundle.selected_single_feature,
                    "predefined_strongest_simple_baseline": predefined_strongest,
                    **result,
                }
            )
        delta_metrics = (
            ["auroc", "auprc", "balanced_accuracy"]
            if bundle.classification
            else ["r2", "spearman", "mae"]
        )
        for baseline in (
            "constant_or_development_mean",
            "task_difficulty_structured",
            "best_single_feature",
        ):
            base = bundle.rep_predictions[baseline]
            for offset, metric in enumerate(delta_metrics):

                def paired(index: np.ndarray, metric: str = metric) -> float:
                    value_function = (
                        _classification_value if bundle.classification else _regression_value
                    )
                    model_metric = value_function(metric, bundle.rep_y[index], full[index])
                    base_metric = value_function(metric, bundle.rep_y[index], base[index])
                    return float(model_metric - base_metric)

                draws = (
                    stratified_candidate_bootstrap(
                        bundle.rep_y,
                        paired,
                        iterations=PREDICTIVE_ITERATIONS,
                        seed=SEED + 100 + offset,
                    )
                    if bundle.classification
                    else candidate_bootstrap(
                        bundle.rep_ids,
                        paired,
                        iterations=ITERATIONS,
                        seed=SEED + 100 + offset,
                    )
                )
                low, high = percentile_ci(draws)
                estimate = paired(np.arange(len(bundle.rep_y)))
                favors_model = low > 0 if metric != "mae" else high < 0
                delta_rows.append(
                    {
                        "target": target,
                        "baseline": baseline,
                        "metric": metric,
                        "delta_model_minus_baseline": estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "paired_ci_supports_full_model": favors_model,
                    }
                )
    return pd.DataFrame(metric_rows), pd.DataFrame(baseline_rows), pd.DataFrame(delta_rows)


def _calibration_operating(
    bundles: dict[str, PredictionBundle],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    calibration_rows, operating_rows, topk_rows = [], [], []
    plot_data: dict[str, dict[str, np.ndarray]] = {}
    for target in ("F_high_state_sensitivity", "E_best_eta_instability"):
        bundle = bundles[target]
        dev_raw = bundle.dev_predictions["full_model"]
        rep_raw = bundle.rep_predictions["full_model"]
        calibrator = fit_platt(bundle.dev_y, dev_raw)
        dev_calibrated = apply_platt(calibrator, dev_raw)
        rep_calibrated = apply_platt(calibrator, rep_raw)
        plot_data[target] = {
            "y": bundle.rep_y,
            "raw": rep_raw,
            "calibrated": rep_calibrated,
        }
        for label, probability in (("raw", rep_raw), ("platt", rep_calibrated)):
            calibration_rows.append(
                {
                    "target": target,
                    "prediction": label,
                    "calibrator_fit_cohort": "development OOF only" if label == "platt" else "none",
                    **classification_metrics(bundle.rep_y, probability),
                    **calibration_summary(bundle.rep_y, probability),
                }
            )
        for name, objective in (("OP-R80", "recall"), ("OP-P80", "precision")):
            threshold = select_threshold(bundle.dev_y, dev_calibrated, objective)
            if threshold is None:
                operating_rows.append(
                    {
                        "target": target,
                        "operating_point": name,
                        "status": "UNSUPPORTED",
                        "selection_cohort": "development OOF only",
                    }
                )
                continue
            result = operating_metrics(bundle.rep_y, rep_calibrated, threshold)
            row: dict[str, Any] = {
                "target": target,
                "operating_point": name,
                "status": "REPORTED",
                "selection_cohort": "development OOF only",
                "reporting_cohort": "archived/retrospective replication cohort",
                **result,
            }
            for offset, metric in enumerate(
                [
                    "flagged_rate",
                    "precision",
                    "recall",
                    "specificity",
                    "fpr",
                    "fnr",
                    "f1",
                    "balanced_accuracy",
                    "lift",
                ]
            ):
                draws = stratified_candidate_bootstrap(
                    bundle.rep_y,
                    lambda index, metric=metric: _operating_value(
                        metric, bundle.rep_y[index], rep_calibrated[index], threshold
                    ),
                    iterations=ITERATIONS,
                    seed=SEED + 200 + offset,
                )
                low, high = percentile_ci(draws)
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            operating_rows.append(row)
        for fraction in (0.10, 0.20, 0.25):
            result = topk_metrics(bundle.rep_y, rep_calibrated, fraction)
            row = {"target": target, **result}
            for offset, metric in enumerate(("capture", "precision", "lift")):
                draws = stratified_candidate_bootstrap(
                    bundle.rep_y,
                    lambda index, metric=metric: topk_metrics(
                        bundle.rep_y[index], rep_calibrated[index], fraction
                    )[metric],
                    iterations=ITERATIONS,
                    seed=SEED + 300 + offset,
                )
                low, high = percentile_ci(draws)
                row[f"{metric}_ci_low"] = low
                row[f"{metric}_ci_high"] = high
            topk_rows.append(row)
    return (
        pd.DataFrame(calibration_rows),
        pd.DataFrame(operating_rows),
        pd.DataFrame(topk_rows),
        plot_data,
    )


def _claims(
    cp04: pd.DataFrame,
    variance: pd.DataFrame,
    rollout: pd.DataFrame,
    predictive: pd.DataFrame,
    deltas: pd.DataFrame,
) -> list[dict[str, Any]]:
    def metric(target: str, name: str) -> pd.Series:
        return predictive[(predictive["target"] == target) & (predictive["metric"] == name)].iloc[0]

    def base(
        claim_id: str,
        short_name: str,
        wording: str,
        tier: str,
        phase: str,
        status: str,
        source: str,
        estimate: float | None,
        ci_low: float | None = None,
        ci_high: float | None = None,
        qualifier: str = "",
    ) -> dict[str, Any]:
        return {
            "claim_id": claim_id,
            "short_name": short_name,
            "candidate_wording": wording,
            "evidence_tier": tier,
            "phase": phase,
            "predeclared_or_posthoc": "predeclared" if tier.startswith("TIER_A") else "posthoc",
            "cohort": "development"
            if tier.startswith("TIER_A")
            else "archived/retrospective replication cohort",
            "N_candidates": 192 if tier.startswith("TIER_A") else 64,
            "N_cells": 2304 if tier.startswith("TIER_A") else 768,
            "metric": short_name,
            "estimate": estimate,
            "ci_method": "candidate-block percentile bootstrap",
            "ci_low": ci_low,
            "ci_high": ci_high,
            "baseline": None,
            "baseline_estimate": None,
            "delta_vs_baseline": None,
            "delta_ci_low": None,
            "delta_ci_high": None,
            "claim_status": status,
            "allowed_wording": wording,
            "required_qualifier": qualifier,
            "prohibited_wording": "UC-OPD efficacy; Oracle; SOTA; pretraining; production; cross-state invariance",
            "source_paths": source,
            "Apple_relevance": "multimodal post-training reliability and evaluation",
            "general_research_relevance": "high",
            "screening_clarity_score": 5 if status == "RESUME_STRONG" else 4,
            "evidence_strength_score": 5 if tier.startswith("TIER_A") else 3,
            "misinterpretation_risk_score": 1 if tier.startswith("TIER_A") else 3,
            "recommended_use": status,
        }

    cp = cp04[cp04["metric"] == "median nine adjacent-eta Spearman"].iloc[0]
    vx = variance[variance["term"] == "candidate_x_state"].iloc[0]
    high = metric("F_high_state_sensitivity", "auroc")
    eta = metric("E_best_eta_instability", "auroc")
    ssi_r2 = metric("B_candidate_SSI", "r2")
    ssi_rho = metric("B_candidate_SSI", "spearman")
    cell = metric("A_cell_utility", "r2")
    claims = [
        base(
            "A1",
            "study_scale",
            "Executed 3,072 one-step interventions and analyzed 24,576 candidate-neighbor rows across three bridge states, four update scales, and eight task families.",
            "TIER_A_PREDECLARED_MEASURED",
            "V3.4",
            "RESUME_STRONG",
            "artifacts/v3.4-analysis-supplement/tables/CELL_CANONICAL.csv; artifacts/v3.4-analysis-supplement/tables/PAIR_CANONICAL.csv",
            3072,
        ),
        base(
            "A2",
            "cp04_stability",
            "Passed the preregistered within-state, task-local multiscale validity gate, reaching median adjacent-scale Spearman 0.876.",
            "TIER_A_PREDECLARED_MEASURED",
            "V34-CP04",
            "RESUME_STRONG",
            "artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json; artifacts/resume-evidence/tables/CP04_RESUME_METRICS.csv",
            cp["estimate"],
            cp["ci_low"],
            cp["ci_high"],
            "Within-state task-local validity; cross-state CP05 later failed and downstream efficacy was not tested.",
        ),
        base(
            "A3",
            "eight_task_cp04",
            "Validated the preregistered multiscale diagnostic across all eight task families and reported task-level uncertainty.",
            "TIER_A_PREDECLARED_MEASURED",
            "V34-CP04",
            "RESUME_STRONG",
            "artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json; artifacts/resume-evidence/tables/CP04_RESUME_METRICS.csv",
            8,
        ),
        base(
            "B1",
            "candidate_state_variance",
            "Quantified candidate-by-state interaction as 22.27% of utility variation versus a 0.37% state main effect.",
            "TIER_B_POSTHOC_DERIVED",
            "analysis supplement",
            "RESUME_WITH_QUALIFIER",
            "artifacts/v3.4-analysis-supplement/tables/VARIANCE_DECOMPOSITION.csv; artifacts/resume-evidence/tables/VARIANCE_CI.csv",
            vx["estimate"],
            vx["ci_low"],
            vx["ci_high"],
            "Post-hoc descriptive variance decomposition; noncausal.",
        ),
        base(
            "B2",
            "rollout_disagreement",
            "Found lower one-step utility disagreement for exact-same rollouts than different rollouts in the archived replication cohort.",
            "TIER_B_POSTHOC_DERIVED",
            "analysis supplement",
            "RESUME_WITH_QUALIFIER",
            "artifacts/v3.4-analysis-supplement/tables/ROLLOUT_SIMILARITY.csv; artifacts/resume-evidence/tables/ROLLOUT_COMPARISON_CI.csv",
            rollout.iloc[0]["same_minus_different_mae"],
            rollout.iloc[0]["ci_low"],
            rollout.iloc[0]["ci_high"],
            "Post-hoc association; not a causal state-effect estimate.",
        ),
        base(
            "B3",
            "resolution_stability",
            "Diagnosed that binary and material-sign decisions reproduced more consistently than continuous rank/agreement summaries.",
            "TIER_B_POSTHOC_DERIVED",
            "analysis supplement",
            "INTERVIEW_ONLY",
            "artifacts/v3.4-analysis-supplement/tables/RESOLUTION_STABILITY.csv",
            0.6823,
            qualifier="Heterogeneous metrics must not be described as a literal percent improvement.",
        ),
        base(
            "C1",
            "high_state_sensitivity",
            "Built a post-hoc diagnostic for high state sensitivity that reached archived-cohort AUROC 0.869 with candidate-level uncertainty.",
            "TIER_C_POSTHOC_PREDICTIVE",
            "analysis supplement",
            "RESUME_WITH_QUALIFIER",
            "artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv",
            high["estimate"],
            high["ci_low"],
            high["ci_high"],
            "Post-hoc model; retrospective archived replication; no adaptive-distillation efficacy claim.",
        ),
        base(
            "C2",
            "ssi_regression",
            "Explained archived-cohort state-sensitivity variation with post-hoc R² 0.482 and Spearman 0.764.",
            "TIER_C_POSTHOC_PREDICTIVE",
            "analysis supplement",
            "INTERVIEW_ONLY",
            "artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv",
            ssi_r2["estimate"],
            ssi_r2["ci_low"],
            ssi_r2["ci_high"],
            f"Post-hoc; Spearman CI {ssi_rho['ci_low']:.3f}–{ssi_rho['ci_high']:.3f}.",
        ),
        base(
            "C3",
            "best_eta_instability",
            "Diagnosed best-update-scale instability with archived-cohort AUROC 0.825.",
            "TIER_C_POSTHOC_PREDICTIVE",
            "analysis supplement",
            "INTERVIEW_ONLY",
            "artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv",
            eta["estimate"],
            eta["ci_low"],
            eta["ci_high"],
            "Post-hoc retrospective diagnostic.",
        ),
        base(
            "C4",
            "cell_utility",
            "Modeled one-step cell utility with archived-cohort R² 0.340.",
            "TIER_C_POSTHOC_PREDICTIVE",
            "analysis supplement",
            "INTERVIEW_ONLY",
            "artifacts/v3.4-analysis-supplement/tables/EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv; artifacts/resume-evidence/tables/PREDICTIVE_METRICS_CI.csv",
            cell["estimate"],
            cell["ci_low"],
            cell["ci_high"],
            "Post-hoc retrospective diagnostic; 64 candidate blocks retaining 12 cells each.",
        ),
        base(
            "D1",
            "eta_headroom",
            "Measured one-step candidate-state eta headroom of 0.0339 in the archived replication cohort.",
            "TIER_D_INTERVIEW_ONLY",
            "analysis supplement",
            "INTERVIEW_ONLY",
            "artifacts/v3.4-analysis-supplement/tables/ONE_STEP_HEADROOM.csv",
            0.03390,
            qualifier="One-step counterfactual headroom only; no actionability or long-horizon claim.",
        ),
        base(
            "P1",
            "adaptive_distillation",
            "Adaptive distillation improvement is unsupported because CP05 failed and downstream efficacy was not tested.",
            "PROHIBITED",
            "V34-CP05",
            "DO_NOT_USE",
            "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json; reports/v3.4/CLAIM_LEDGER.md",
            None,
            qualifier="Requires a new preregistered protocol and experiment.",
        ),
    ]
    high_delta = deltas[
        (deltas["target"] == "F_high_state_sensitivity")
        & (deltas["baseline"] == "best_single_feature")
        & (deltas["metric"] == "auroc")
    ].iloc[0]
    high_claim = next(claim for claim in claims if claim["claim_id"] == "C1")
    high_claim.update(
        {
            "baseline": "development-selected best single feature",
            "delta_vs_baseline": high_delta["delta_model_minus_baseline"],
            "delta_ci_low": high_delta["ci_low"],
            "delta_ci_high": high_delta["ci_high"],
        }
    )
    scale_claim = next(claim for claim in claims if claim["claim_id"] == "A1")
    scale_claim.update(
        {
            "cohort": "development + archived/retrospective replication cohorts",
            "N_candidates": 256,
            "N_cells": 3072,
        }
    )
    variance_claim = next(claim for claim in claims if claim["claim_id"] == "B1")
    variance_claim.update(
        {
            "cohort": "development + archived/retrospective replication cohorts",
            "N_candidates": 256,
            "N_cells": 3072,
        }
    )
    validate_claims(claims)
    return claims


def _figures(
    cp04: pd.DataFrame,
    variance: pd.DataFrame,
    rollout: pd.DataFrame,
    predictive: pd.DataFrame,
    baselines: pd.DataFrame,
    operating: pd.DataFrame,
    claims: pd.DataFrame,
    plot_data: dict[str, dict[str, np.ndarray]],
    output: Path,
) -> None:
    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(output / name, dpi=160)
        plt.close()

    task = cp04[cp04["scope"] != "overall"]
    plt.figure(figsize=(9, 4.5))
    plt.errorbar(
        task["scope"],
        task["estimate"],
        yerr=[task["estimate"] - task["ci_low"], task["ci_high"] - task["estimate"]],
        fmt="o",
    )
    plt.axhline(0.10, color="red", linestyle="--", label="task floor")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Median adjacent-eta Spearman")
    plt.title("Within-state task-local multiscale stability (CP04)")
    plt.legend()
    save("01_CP04_WITHIN_STATE_STABILITY.png")

    terms = variance.iloc[:2]
    plt.bar(
        terms["term"],
        terms["estimate"],
        yerr=[terms["estimate"] - terms["ci_low"], terms["ci_high"] - terms["estimate"]],
        capsize=5,
    )
    plt.ylabel("Variance fraction")
    plt.title("Candidate × state and state main-effect shares")
    save("02_VARIANCE_DECOMPOSITION_WITH_CI.png")

    row = rollout.iloc[0]
    plt.bar(
        ["exact same", "different"], [row["exact_same_rollout_mae"], row["different_rollout_mae"]]
    )
    plt.ylabel("Mean absolute utility disagreement")
    plt.title(
        f"Same − different = {row['same_minus_different_mae']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
    )
    save("03_ROLLOUT_DISAGREEMENT_WITH_CI.png")

    for target, filename, title in (
        ("F_high_state_sensitivity", "04_HIGH_SSI_ROC_PR_WITH_CI.png", "High state sensitivity"),
        ("E_best_eta_instability", "06_BEST_ETA_INSTABILITY_ROC_PR.png", "Best-eta instability"),
    ):
        subset = predictive[
            (predictive["target"] == target) & predictive["metric"].isin(["auroc", "auprc"])
        ]
        plt.bar(
            subset["metric"],
            subset["estimate"],
            yerr=[subset["estimate"] - subset["ci_low"], subset["ci_high"] - subset["estimate"]],
            capsize=5,
        )
        plt.ylim(0, 1)
        plt.title(f"{title}: archived replication")
        save(filename)

    data = plot_data["F_high_state_sensitivity"]
    plt.figure(figsize=(8, 4))
    for label in ("raw", "calibrated"):
        probability = data[label]
        order = np.argsort(probability)
        groups = np.array_split(order, 5)
        plt.plot(
            [probability[g].mean() for g in groups],
            [data["y"][g].mean() for g in groups],
            marker="o",
            label=label,
        )
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.legend()
    plt.title("High-state-sensitivity reliability diagram")
    save("05_HIGH_SSI_CALIBRATION.png")

    subset = baselines[baselines["target"] == "F_high_state_sensitivity"]
    plt.barh(subset["model_or_baseline"], subset["auroc"])
    plt.xlabel("Archived-cohort AUROC")
    save("07_MODEL_VS_SIMPLE_BASELINES.png")

    supported = operating[operating["status"] == "REPORTED"]
    x = np.arange(len(supported))
    plt.scatter(supported["recall"], supported["precision"], c=x)
    for _, row in supported.iterrows():
        plt.annotate(
            f"{row['target']} {row['operating_point']}",
            (row["recall"], row["precision"]),
            fontsize=7,
        )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Development-selected operating points")
    save("08_OPERATING_POINT_TRADEOFF.png")

    matrix = claims.pivot_table(
        index="short_name",
        columns="evidence_tier",
        values="evidence_strength_score",
        aggfunc="max",
        fill_value=0,
    )
    plt.figure(figsize=(9, 6))
    plt.imshow(matrix.to_numpy(), aspect="auto", cmap="Blues")
    plt.yticks(range(len(matrix.index)), matrix.index)
    plt.xticks(range(len(matrix.columns)), matrix.columns, rotation=30, ha="right")
    plt.colorbar(label="Evidence strength")
    plt.title("Resume claim strength matrix")
    save("09_RESUME_CLAIM_STRENGTH_MATRIX.png")


def _cp04_cache_key(cell: pd.DataFrame, frozen: dict[str, Any]) -> str:
    identity = hashlib.sha256()
    identity.update(cell.to_csv(index=True, lineterminator="\n").encode("utf-8"))
    identity.update(json.dumps(frozen, sort_keys=True).encode("utf-8"))
    identity.update(f"{SEED}/{ITERATIONS}/{np.__version__}/{pd.__version__}".encode())
    for module in ("cli.py", "bootstrap.py", "metrics.py"):
        identity.update(Path(__file__).with_name(module).read_bytes())
    return identity.hexdigest()


def _resume_cp04(path: Path, cell: pd.DataFrame, frozen: dict[str, Any]) -> pd.DataFrame:
    key = _cp04_cache_key(cell, frozen)
    receipt = path.with_suffix(".cache.json")
    if path.is_file() and receipt.is_file():
        try:
            metadata = json.loads(receipt.read_bytes())
            raw = path.read_bytes()
            if metadata == {"input": key, "output": hashlib.sha256(raw).hexdigest()}:
                return pd.read_csv(io.BytesIO(raw), float_precision="round_trip")
        except (ValueError, OSError):
            pass
    table = _cp04(cell, frozen)
    raw = table.to_csv(index=False, lineterminator="\n").encode("utf-8")
    path.write_bytes(raw)
    receipt.write_text(
        json.dumps({"input": key, "output": hashlib.sha256(raw).hexdigest()}, sort_keys=True),
        encoding="utf-8",
    )
    return table


def run() -> None:
    table_dir, figure_dir, report_dir = _paths()
    audit = verify_frozen_science()
    tables = load_sources()
    counts = validate_source_counts(tables)
    _write_csv(source_manifest(tables), table_dir / "SOURCE_REPLAY.csv")
    cp04_json = read_json(
        repository_root() / "artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json"
    )
    cp05_json = read_json(
        repository_root() / "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json"
    )
    cp04_path = table_dir / "CP04_RESUME_METRICS.csv"
    cp04 = _resume_cp04(cp04_path, tables["cell"], cp04_json)
    cp05 = _cp05(cp05_json)
    variance = _variance_ci(tables["cell"])
    rollout = _rollout_ci(tables["rollout"])
    bundles = all_bundles(
        tables["cell"],
        tables["sensitivity"],
        tables["curves"],
        tables["predictions"],
    )
    predictive, baselines, deltas = _metric_tables(bundles)
    calibration, operating, topk, plot_data = _calibration_operating(bundles)
    claims = pd.DataFrame(_claims(cp04, variance, rollout, predictive, deltas))
    apple_data = pd.DataFrame(
        [
            [
                "multimodal/VLM adaptation",
                "STRONGLY_SUPPORTED",
                "Qwen3-VL 2B/4B teacher-student study",
            ],
            [
                "post-training/distillation methodology",
                "STRONGLY_SUPPORTED",
                "Measured adapter updates and sequence-level KD workflow",
            ],
            [
                "experimental design and reliability",
                "STRONGLY_SUPPORTED",
                "Preregistered gates, replay, block uncertainty",
            ],
            [
                "evaluation pipelines and failure analysis",
                "STRONGLY_SUPPORTED",
                "CP04 PASS retained alongside CP05 FAIL",
            ],
            [
                "Python/PyTorch implementation",
                "STRONGLY_SUPPORTED",
                "Repository implementation and tests",
            ],
            [
                "alignment-like reliability",
                "PARTIALLY_SUPPORTED",
                "Reliability methods transfer conceptually; no RL alignment result",
            ],
            ["pretraining or true mid-training", "NOT_SUPPORTED", "No measured VLM-Forge evidence"],
            [
                "reward-model training or large-scale RL",
                "NOT_SUPPORTED",
                "No measured VLM-Forge evidence",
            ],
            ["Apple-silicon optimization", "NOT_SUPPORTED", "No measured VLM-Forge evidence"],
            ["image/video generation training", "NOT_SUPPORTED", "No measured VLM-Forge evidence"],
            ["product deployment", "NOT_SUPPORTED", "No measured VLM-Forge evidence"],
        ],
        columns=["role_requirement", "support", "evidence_or_gap"],
    )
    outputs = {
        "CP04_RESUME_METRICS.csv": cp04,
        "CP05_CONTEXT.csv": cp05,
        "VARIANCE_CI.csv": variance,
        "ROLLOUT_COMPARISON_CI.csv": rollout,
        "PREDICTIVE_METRICS_CI.csv": predictive,
        "SIMPLE_BASELINE_RESULTS.csv": baselines,
        "PAIRED_MODEL_BASELINE_DELTAS.csv": deltas,
        "CALIBRATION_RESULTS.csv": calibration,
        "OPERATING_POINT_RESULTS.csv": operating,
        "TOPK_CAPTURE_RESULTS.csv": topk,
        "RESUME_CLAIM_AUDIT.csv": claims,
        "APPLE_EVIDENCE_MAP_DATA.csv": apple_data,
    }
    for name, frame in outputs.items():
        if name != cp04_path.name:
            _write_csv(frame, table_dir / name)
    artifact_root = repository_root() / "artifacts/resume-evidence"
    (artifact_root / "RESUME_CLAIM_AUDIT.json").write_text(
        json.dumps(claims.where(pd.notna(claims), None).to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    _figures(
        cp04, variance, rollout, predictive, baselines, operating, claims, plot_data, figure_dir
    )
    context = {
        "audit": audit,
        "counts": counts,
        "cp04": cp04,
        "cp05": cp05,
        "variance": variance,
        "rollout": rollout,
        "predictive": predictive,
        "baselines": baselines,
        "deltas": deltas,
        "calibration": calibration,
        "operating": operating,
        "topk": topk,
        "claims": claims,
        "apple": apple_data,
    }
    write_reports(report_dir, context)
    checkpoint = {
        "terminal_state": "RE-CP05_LOCAL_CI_PENDING",
        "completed_checkpoints": [
            "RE-CP00_SOURCE_AND_CLAIMS_VALID",
            "RE-CP01_UNCERTAINTY_COMPLETE",
            "RE-CP02_BASELINE_CALIBRATION_COMPLETE",
            "RE-CP03_CLAIM_AUDIT_COMPLETE",
            "RE-CP04_RESUME_PACK_COMPLETE",
        ],
        "seed": SEED,
        "global_bootstrap_iterations": ITERATIONS,
        "predictive_bootstrap_iterations": PREDICTIVE_ITERATIONS,
        "scientific_state": audit,
        "new_vlm_gpu_or_protected_work": False,
    }
    (artifact_root / "TERMINAL_STATE.json").write_text(
        json.dumps(checkpoint, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run"], nargs="?", default="run")
    parser.parse_args()
    run()


if __name__ == "__main__":
    main()
