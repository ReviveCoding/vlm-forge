# mypy: disable-error-code=import-untyped

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, cast

import networkx as nx
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

from vlmforge.v33_analysis.constants import ART, HEAVY, MATERIAL, ROOT, SEED, TABLES
from vlmforge.v33_analysis.io import checkpoint, identity, now, read_json, sha256_file, write_json
from vlmforge.v33_analysis.metrics import (
    adjust_pvalues,
    exact_leave_one_out_spearman,
    material_state,
    safe_kendall,
    safe_spearman,
    selection_metrics,
    slice_metrics,
    standardized_effect,
    transition_counts,
)


def persist(
    name: str, frame: pd.DataFrame, evidence_class: str = "POSTHOC_DERIVED"
) -> dict[str, Any]:
    frame = frame.copy()
    if "supplement_protocol_id" not in frame:
        frame.insert(
            0, "supplement_protocol_id", identity(evidence_class)["supplement_protocol_id"]
        )
    if "source_manifest" not in frame:
        frame.insert(1, "source_manifest", identity(evidence_class)["source_manifest"])
    if "evidence_class" not in frame:
        frame.insert(2, "evidence_class", evidence_class)
    TABLES.mkdir(parents=True, exist_ok=True)
    heavy = HEAVY / "tables"
    heavy.mkdir(parents=True, exist_ok=True)
    parquet = heavy / f"{name}.parquet"
    csv = TABLES / f"{name}.csv"
    frame.to_parquet(parquet, index=False)
    frame.to_csv(csv, index=False)
    return {
        "rows": len(frame),
        "parquet": str(parquet),
        "parquet_sha256": sha256_file(parquet),
        "csv": str(csv),
        "csv_sha256": sha256_file(csv),
    }


def global_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    rho, rho_p = safe_spearman(frame.u_small, frame.u_reference)
    if rho is None:
        raise ValueError("Global Spearman is undefined")
    tau, tau_p = safe_kendall(frame.u_small, frame.u_reference)
    pearson = stats.pearsonr(frame.u_small, frame.u_reference)
    rng = np.random.default_rng(SEED)
    stratified: list[float] = []
    for _ in range(5000):
        pieces = [g.iloc[rng.integers(0, len(g), len(g))] for _, g in frame.groupby("task_family")]
        sample = pd.concat(pieces)
        value, _ = safe_spearman(sample.u_small, sample.u_reference)
        if value is not None:
            stratified.append(value)
    permutations = np.empty(5000)
    ref = frame.u_reference.to_numpy()
    for index in range(5000):
        permutations[index] = stats.spearmanr(frame.u_small, rng.permutation(ref)).statistic
    p_perm = float((1 + np.sum(np.abs(permutations) >= abs(float(rho)))) / 5001)
    state = frame.u_reference.map(material_state)
    archived_statistics = read_json(ROOT / "artifacts/v3.3/analysis/FINAL_STATISTICS.json")
    archived_interval = archived_statistics["descriptive_candidate_bootstrap_95_interval"]
    values: dict[str, Any] = {
        **identity(),
        "timestamp": now(),
        "n": len(frame),
        "spearman": rho,
        "spearman_raw_p": rho_p,
        "kendall_tau_b": tau,
        "kendall_raw_p": tau_p,
        "pearson_magnitude_diagnostic": float(pearson.statistic),
        "pearson_raw_p": float(pearson.pvalue),
        "sign_agreement": float((np.sign(frame.u_small) == np.sign(frame.u_reference)).mean()),
        "material_positive": int((state == "positive").sum()),
        "material_harmful": int((state == "harmful").sum()),
        "material_neutral": int((state == "neutral").sum()),
        "median_magnitude_ratio": float(
            np.median(frame.u_reference.abs() / np.maximum(frame.u_small.abs(), 1e-12))
        ),
        "outlier_rate_archived_rule": float(
            (frame.u_reference.abs() > 10 * frame.u_reference.abs().median()).mean()
        ),
        "task_stratified_bootstrap_95_interval": [
            float(np.quantile(stratified, 0.025)),
            float(np.quantile(stratified, 0.975)),
        ],
        "task_stratified_bootstrap_valid": len(stratified),
        "permutation_iterations": 5000,
        "permutation_two_sided_p": p_perm,
        "archived_candidate_bootstrap": {
            "iterations": int(archived_statistics["bootstrap_requested"]),
            "nondegenerate": int(archived_statistics["bootstrap_nondegenerate"]),
            "descriptive_95_interval": archived_interval,
            "source": "artifacts/v3.3/analysis/FINAL_STATISTICS.json",
            "confirmatory_for_cp02": False,
        },
        "archived_candidate_bootstrap_95_interval": archived_interval,
        "official_gate_threshold": 0.5,
        "official_gate_decision": "FAIL_UNCHANGED",
    }
    for scale in ["small", "reference"]:
        x = frame[f"u_{scale}"]
        values[f"{scale}_distribution"] = {
            "mean": float(x.mean()),
            "median": float(x.median()),
            "std": float(x.std(ddof=1)),
            "iqr": float(x.quantile(0.75) - x.quantile(0.25)),
            "quantiles": {
                str(q): float(x.quantile(q))
                for q in [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1]
            },
        }
        n = frame[f"update_norm_{scale}"]
        values[f"update_norm_{scale}"] = {
            "mean": float(n.mean()),
            "std": float(n.std()),
            "min": float(n.min()),
            "max": float(n.max()),
        }
    return values


def core_slicing(frame: pd.DataFrame) -> dict[str, Any]:
    working = frame.copy()
    for feature in ["u_small", "u_reference", "curvature_residual", "absolute_rank_shift"]:
        median = float(working[feature].median())
        mad = float((working[feature] - median).abs().median())
        scale = 1.4826 * mad
        working[f"mad_robust_score_{feature}"] = (
            (working[feature] - median) / scale if scale > 0 else np.nan
        )
    quartile_features = [
        "completion_length",
        "student_entropy",
        "student_teacher_jsd",
        "ground_truth_loss",
        "kd_gradient_norm",
        "gradient_alignment",
    ]
    cutpoints: dict[str, list[float]] = {}
    for feature in quartile_features:
        edges = np.unique(working[feature].quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy())
        cutpoints[feature] = [float(x) for x in edges]
        working[f"{feature}_quartile"] = pd.cut(
            working[feature], bins=edges, include_lowest=True, duplicates="drop"
        ).astype(str)
    rng = np.random.default_rng(SEED + 1)
    rows: list[dict[str, Any]] = []
    dimensions = [
        "task_family",
        "difficulty",
        "gate_split",
        "layout",
        "same_task_neighbor_count",
        "teacher_correct_diagnostic",
        "student_rollout_correct_diagnostic",
    ] + [f"{x}_quartile" for x in quartile_features]
    for dimension in dimensions:
        for value, group in working.groupby(dimension, dropna=False):
            rows.append(
                {
                    "dimension": dimension,
                    "value": str(value),
                    **slice_metrics(group, f"{dimension}={value}", rng),
                }
            )
    for label, mask in [
        ("same_task_zero_vs_yes:zero", working.same_task_neighbor_count == 0),
        ("same_task_zero_vs_yes:at_least_one", working.same_task_neighbor_count >= 1),
        ("same_task_four_vs_less:four", working.same_task_neighbor_count == 4),
        ("same_task_four_vs_less:less_than_four", working.same_task_neighbor_count < 4),
    ]:
        rows.append(
            {
                "dimension": label.split(":")[0],
                "value": label.split(":")[1],
                **slice_metrics(working[mask], label, rng),
            }
        )
    slices = pd.DataFrame(rows)
    task_diff = pd.DataFrame(
        [
            {
                "task_family": task,
                "difficulty": difficulty,
                **slice_metrics(g, f"{task}|{difficulty}", rng),
            }
            for (task, difficulty), g in working.groupby(["task_family", "difficulty"])
        ]
    )
    neighbor = slices[
        slices.dimension.isin(
            ["same_task_neighbor_count", "same_task_zero_vs_yes", "same_task_four_vs_less"]
        )
    ].copy()
    transitions = pd.DataFrame(
        [
            {"from": a, "to": b, "count": transition_counts(working)[f"{a}_to_{b}"]}
            for a in ["positive", "neutral", "harmful"]
            for b in ["positive", "neutral", "harmful"]
        ]
    )
    topk = pd.DataFrame(
        [
            selection_metrics(working, fraction, top)
            for fraction in [0.05, 0.10, 0.20, 0.25, 0.33, 0.50]
            for top in [True, False]
        ]
    )
    full_rho_value = safe_spearman(working.u_small, working.u_reference)[0]
    if full_rho_value is None:
        raise ValueError("Full-sample Spearman is undefined")
    full_rho = float(full_rho_value)
    leave_rows: list[dict[str, Any]] = []
    for dimension in ["task_family", "difficulty", "same_task_neighbor_count"]:
        for value, group in working.groupby(dimension):
            remainder = working[working[dimension] != value]
            rho = safe_spearman(remainder.u_small, remainder.u_reference)[0]
            leave_rows.append(
                {
                    "dimension": dimension,
                    "removed_slice": str(value),
                    "removed_n": len(group),
                    "remaining_n": len(remainder),
                    "rho_without_slice": rho,
                    "delta_from_full_rho": None if rho is None else rho - full_rho,
                }
            )
    leave_slice = pd.DataFrame(leave_rows)
    loo = exact_leave_one_out_spearman(working)
    top_influential = working.merge(loo.head(20), on="candidate_id").sort_values(
        "absolute_influence", ascending=False
    )
    rank_top = working.nlargest(20, "absolute_rank_shift")
    thresholds = [0, 0.00025, 0.0005, 0.001, 0.002, 0.005]
    thresholds += [
        float(x) for x in working.u_reference.abs().quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unique()
    ]
    material_rows = []
    for threshold in sorted(set(thresholds)):
        keep = (working.u_small.abs() >= threshold) | (working.u_reference.abs() >= threshold)
        subset = working[keep]
        states = pd.Series(
            [material_state(float(value), threshold) for value in subset.u_reference],
            index=subset.index,
        )
        material_rows.append(
            {
                "threshold": threshold,
                "threshold_type": "predeclared" if threshold == MATERIAL else "posthoc_sensitivity",
                "retained_n": len(subset),
                "positive_count": int((states == "positive").sum()),
                "harmful_count": int((states == "harmful").sum()),
                "neutral_count": int((states == "neutral").sum()),
                "spearman": safe_spearman(subset.u_small, subset.u_reference)[0],
                "kendall_tau_b": safe_kendall(subset.u_small, subset.u_reference)[0],
                "sign_agreement": float(
                    (np.sign(subset.u_small) == np.sign(subset.u_reference)).mean()
                ),
                "top_25_jaccard": selection_metrics(subset, 0.25, True)["jaccard"],
                "bottom_25_jaccard": selection_metrics(subset, 0.25, False)["jaccard"],
            }
        )
    material = pd.DataFrame(material_rows)
    outlier = pd.concat(
        [
            working.nlargest(20, "absolute_rank_shift").assign(outlier_type="absolute_rank_shift"),
            working.reindex(working.u_reference.abs().nlargest(20).index).assign(
                outlier_type="absolute_reference_utility"
            ),
            working.reindex(working.curvature_residual.abs().nlargest(20).index).assign(
                outlier_type="absolute_curvature"
            ),
            top_influential.drop(
                columns=["rho_without_i", "delta_rho_i", "absolute_influence"]
            ).assign(outlier_type="loo_spearman_influence"),
        ],
        ignore_index=True,
    )
    cohort_numeric = [
        "student_entropy",
        "student_teacher_jsd",
        "ground_truth_loss",
        "kd_loss",
        "kd_gradient_norm",
        "gradient_alignment",
        "completion_length",
        "curvature_residual",
        "nonlinearity_index",
        "mean_neighbor_reuse",
        "same_task_neighbor_count",
    ]
    cohort_rows = []
    for cohort, group in working.groupby("material_transition"):
        rest = working[working.material_transition != cohort]
        record: dict[str, Any] = {
            "cohort": cohort,
            "n": len(group),
            "task_distribution": json.dumps(
                group.task_family.value_counts().sort_index().to_dict()
            ),
            "difficulty_distribution": json.dumps(
                group.difficulty.value_counts().sort_index().to_dict()
            ),
            "teacher_correct_rate": float(group.teacher_correct_diagnostic.mean()),
            "student_correct_rate": float(group.student_rollout_correct_diagnostic.mean()),
        }
        for feature in cohort_numeric:
            record[f"mean_{feature}"] = float(
                group[feature].replace([np.inf, -np.inf], np.nan).mean()
            )
            record[f"standardized_effect_vs_rest_{feature}"] = standardized_effect(
                group[feature].replace([np.inf, -np.inf], np.nan),
                rest[feature].replace([np.inf, -np.inf], np.nan),
            )
        cohort_rows.append(record)
    cohorts = pd.DataFrame(cohort_rows)
    winsor = working.copy()
    for col in ["u_small", "u_reference"]:
        winsor[col] = winsor[col].clip(winsor[col].quantile(0.01), winsor[col].quantile(0.99))
    sensitivity = {
        **identity("POSTHOC_SENSITIVITY"),
        "winsorized_1_99_spearman": safe_spearman(winsor.u_small, winsor.u_reference)[0],
        "extreme_utility_top20_excluded_spearman": safe_spearman(
            working.drop(working.u_reference.abs().nlargest(20).index).u_small,
            working.drop(working.u_reference.abs().nlargest(20).index).u_reference,
        )[0],
        "official_untrimmed_spearman": full_rho,
        "robust_rank_correlation_spearman": safe_spearman(working.u_small, working.u_reference)[0],
        "robust_rank_correlation_kendall_tau_b": safe_kendall(working.u_small, working.u_reference)[
            0
        ],
        "mad_score_definition": "(x - median(x)) / (1.4826 * median_absolute_deviation)",
    }
    records = {
        "SLICE_METRICS": persist("SLICE_METRICS", slices),
        "TASK_DIFFICULTY_METRICS": persist("TASK_DIFFICULTY_METRICS", task_diff),
        "SAME_TASK_NEIGHBOR_METRICS": persist("SAME_TASK_NEIGHBOR_METRICS", neighbor),
        "SIGN_TRANSITIONS": persist("SIGN_TRANSITIONS", transitions),
        "TOPK_STABILITY": persist("TOPK_STABILITY", topk),
        "LEAVE_ONE_SLICE_OUT": persist("LEAVE_ONE_SLICE_OUT", leave_slice),
        "LEAVE_ONE_CANDIDATE_OUT": persist("LEAVE_ONE_CANDIDATE_OUT", loo),
        "TOP_INFLUENTIAL_CANDIDATES": persist("TOP_INFLUENTIAL_CANDIDATES", top_influential),
        "RANK_SHIFT_TOP20": persist("RANK_SHIFT_TOP20", rank_top),
        "MATERIALITY_SENSITIVITY": persist("MATERIALITY_SENSITIVITY", material),
        "OUTLIER_SENSITIVITY_TOP20": persist("OUTLIER_SENSITIVITY_TOP20", outlier),
        "SIGN_TRANSITION_COHORTS": persist("SIGN_TRANSITION_COHORTS", cohorts),
    }
    summary = {
        **identity(),
        "timestamp": now(),
        "quartile_cutpoints": cutpoints,
        "tables": records,
        "outlier_sensitivity": sensitivity,
    }
    path = ART / "CORE_SLICING_SUMMARY.json"
    write_json(path, summary)
    checkpoint(
        "AS-CP02_CORE_SLICING_COMPLETE",
        {
            "all_required_slices": True,
            "rank_stability": True,
            "transitions": True,
            "leave_one_out": True,
            "materiality_sensitivity": True,
        },
        [path, *[Path(x["csv"]) for x in records.values()]],
    )
    return {
        "working": working,
        "summary": summary,
        "tables": {
            "slices": slices,
            "task_diff": task_diff,
            "neighbor": neighbor,
            "transitions": transitions,
            "topk": topk,
            "leave_slice": leave_slice,
            "loo": loo,
            "material": material,
        },
    }


def _group_summary(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                **dict(zip(columns, keys if isinstance(keys, tuple) else (keys,), strict=True)),
                "n": len(g),
                "mean_curvature_residual": float(g.curvature_residual.mean()),
                "median_abs_curvature": float(g.curvature_residual.abs().median()),
                "mean_nonlinearity_index": float(
                    g.nonlinearity_index.replace([np.inf, -np.inf], np.nan).mean()
                ),
                "spearman_abs_rank_vs_abs_curvature": safe_spearman(
                    g.absolute_rank_shift, g.curvature_residual.abs()
                )[0],
            }
            for keys, g in frame.groupby(columns, dropna=False)
        ]
    )


def _pair_regression(pair: pd.DataFrame, model: str, formula: str) -> pd.DataFrame:
    data = pair.copy()
    for feature in [
        "student_teacher_jsd",
        "student_entropy",
        "ground_truth_loss",
        "gradient_alignment",
    ]:
        sd = float(data[feature].std(ddof=0))
        data[f"z_{feature}"] = (data[feature] - data[feature].mean()) / (sd if sd else 1)
    fitted = ols(formula, data=data).fit()
    candidate_groups, neighbor_groups = two_way_cluster_groups(data)
    both, candidate_cov, neighbor_cov = cov_cluster_2groups(
        fitted, candidate_groups, neighbor_groups
    )
    se = np.sqrt(np.maximum(np.diag(both), 0))
    conventional_se = np.asarray(fitted.bse, dtype=float)
    candidate_se = np.sqrt(np.maximum(np.diag(candidate_cov), 0))
    neighbor_se = np.sqrt(np.maximum(np.diag(neighbor_cov), 0))
    rows = []
    for i, term in enumerate(fitted.params.index):
        coefficient = float(fitted.params.iloc[i])
        standard_error = float(se[i])
        z = coefficient / standard_error if standard_error > 0 else math.nan
        p = float(2 * stats.norm.sf(abs(z))) if math.isfinite(z) else None
        rows.append(
            {
                "model": model,
                "term": term,
                "coefficient": coefficient,
                "two_way_clustered_se": standard_error,
                "conventional_ols_se": float(conventional_se[i]),
                "candidate_clustered_se": float(candidate_se[i]),
                "neighbor_clustered_se": float(neighbor_se[i]),
                "two_way_to_conventional_se_ratio": (
                    standard_error / float(conventional_se[i]) if conventional_se[i] > 0 else None
                ),
                "ci_low": coefficient - 1.96 * standard_error,
                "ci_high": coefficient + 1.96 * standard_error,
                "raw_p": p,
                "effect_size_standardized_delta_ce": coefficient / float(data.delta_ce.std(ddof=0)),
                "n": len(data),
                "candidate_clusters": data.candidate_id.nunique(),
                "neighbor_clusters": data.neighbor_id.nunique(),
                "covariance": "statsmodels_cov_cluster_2groups_candidate_neighbor",
            }
        )
    return pd.DataFrame(rows)


def two_way_cluster_groups(
    pair: pd.DataFrame,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Construct deterministic candidate and neighbor cluster codes."""
    candidate = pd.Categorical(pair["candidate_id"]).codes.astype(np.int64)
    neighbor = pd.Categorical(pair["neighbor_id"]).codes.astype(np.int64)
    if len(candidate) != len(pair) or len(neighbor) != len(pair):
        raise ValueError("Cluster group length mismatch")
    if np.any(candidate < 0) or np.any(neighbor < 0):
        raise ValueError("Missing cluster identifier")
    return candidate, neighbor


def curvature_dependence(frame: pd.DataFrame, pair: pd.DataFrame) -> dict[str, Any]:
    working = frame.copy()
    for feature in ["student_teacher_jsd", "ground_truth_loss", "gradient_alignment"]:
        working[f"{feature}_quartile"] = pd.qcut(working[feature], 4, duplicates="drop").astype(str)
    summaries = pd.concat(
        [
            _group_summary(working, [dimension]).assign(dimension=dimension)
            for dimension in [
                "task_family",
                "difficulty",
                "same_task_neighbor_count",
                "teacher_correct_diagnostic",
                "student_teacher_jsd_quartile",
                "ground_truth_loss_quartile",
                "gradient_alignment_quartile",
                "material_transition",
            ]
        ],
        ignore_index=True,
    )
    same_cross_rows = []
    for candidate_id, g in pair.groupby("candidate_id"):
        c = working.loc[working.candidate_id == candidate_id].iloc[0]
        for subset_name, mask in [("same_task", g.same_task), ("cross_task", ~g.same_task)]:
            for eta_name, s in g[mask].groupby("eta_name"):
                same_cross_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "task_family": c.task_family,
                        "same_task_neighbor_count": c.same_task_neighbor_count,
                        "component": subset_name,
                        "eta_name": eta_name,
                        "n_neighbors": len(s),
                        "utility": float(s.delta_ce.mean()),
                    }
                )
    same_cross = pd.DataFrame(same_cross_rows)
    stability_rows = []
    for component, g in same_cross.groupby("component"):
        pivot = g.pivot(index="candidate_id", columns="eta_name", values="utility").dropna()
        stability_rows.append(
            {
                "component": component,
                "candidate_n": len(pivot),
                "spearman": safe_spearman(pivot.eta_small, pivot.eta_reference)[0],
                "kendall_tau_b": safe_kendall(pivot.eta_small, pivot.eta_reference)[0],
                "sign_agreement": float(
                    (np.sign(pivot.eta_small) == np.sign(pivot.eta_reference)).mean()
                ),
            }
        )
    stability = pd.DataFrame(stability_rows)
    transfer = pd.DataFrame(
        [
            {
                "candidate_task": ct,
                "neighbor_task": nt,
                "pair_count": g[["candidate_id", "neighbor_id"]].drop_duplicates().shape[0],
                "mean_delta_small": float(g[g.eta_name == "eta_small"].delta_ce.mean()),
                "mean_delta_reference": float(g[g.eta_name == "eta_reference"].delta_ce.mean()),
                "median_reference_delta": float(g[g.eta_name == "eta_reference"].delta_ce.median()),
                "positive_pair_rate_reference": float(
                    (g[g.eta_name == "eta_reference"].delta_ce >= MATERIAL).mean()
                ),
                "harmful_pair_rate_reference": float(
                    (g[g.eta_name == "eta_reference"].delta_ce <= -MATERIAL).mean()
                ),
                "scale_response_difference": float(
                    g[g.eta_name == "eta_reference"].delta_ce.mean()
                    - 2 * g[g.eta_name == "eta_small"].delta_ce.mean()
                ),
                "normalized_reference_rate": float(
                    g[g.eta_name == "eta_reference"].delta_ce.mean() / 0.02
                ),
            }
            for (ct, nt), g in pair.groupby(["candidate_task", "neighbor_task"])
        ]
    )
    task_levels = sorted(set(pair.candidate_task) | set(pair.neighbor_task))
    task_grid = pd.MultiIndex.from_product(
        [task_levels, task_levels], names=["candidate_task", "neighbor_task"]
    ).to_frame(index=False)
    transfer = task_grid.merge(
        transfer,
        on=["candidate_task", "neighbor_task"],
        how="left",
        validate="one_to_one",
    )
    transfer["pair_count"] = transfer.pair_count.fillna(0).astype(int)
    diff_transfer = pd.DataFrame(
        [
            {
                "candidate_difficulty": cd,
                "neighbor_difficulty": nd,
                "pair_count": g[["candidate_id", "neighbor_id"]].drop_duplicates().shape[0],
                "mean_delta_small": float(g[g.eta_name == "eta_small"].delta_ce.mean()),
                "mean_delta_reference": float(g[g.eta_name == "eta_reference"].delta_ce.mean()),
                "median_reference_delta": float(g[g.eta_name == "eta_reference"].delta_ce.median()),
                "positive_pair_rate_reference": float(
                    (g[g.eta_name == "eta_reference"].delta_ce >= MATERIAL).mean()
                ),
                "harmful_pair_rate_reference": float(
                    (g[g.eta_name == "eta_reference"].delta_ce <= -MATERIAL).mean()
                ),
                "scale_response_difference": float(
                    g[g.eta_name == "eta_reference"].delta_ce.mean()
                    - 2 * g[g.eta_name == "eta_small"].delta_ce.mean()
                ),
                "normalized_reference_rate": float(
                    g[g.eta_name == "eta_reference"].delta_ce.mean() / 0.02
                ),
            }
            for (cd, nd), g in pair.groupby(["candidate_difficulty", "neighbor_difficulty"])
        ]
    )
    difficulty_levels = sorted(set(pair.candidate_difficulty) | set(pair.neighbor_difficulty))
    difficulty_grid = pd.MultiIndex.from_product(
        [difficulty_levels, difficulty_levels],
        names=["candidate_difficulty", "neighbor_difficulty"],
    ).to_frame(index=False)
    diff_transfer = difficulty_grid.merge(
        diff_transfer,
        on=["candidate_difficulty", "neighbor_difficulty"],
        how="left",
        validate="one_to_one",
    )
    diff_transfer["pair_count"] = diff_transfer.pair_count.fillna(0).astype(int)
    neighborhoods: dict[str, list[str]] = {
        str(candidate_id): [str(value) for value in neighbors]
        for candidate_id, neighbors in frame.set_index("candidate_id").neighborhood_ids.items()
    }
    graph = nx.Graph()
    for candidate_id, neighbors in neighborhoods.items():
        for neighbor in neighbors:
            graph.add_edge(f"c:{candidate_id}", f"n:{neighbor}")
    components = sorted([len(x) for x in nx.connected_components(graph)], reverse=True)
    overlap_rows = []
    candidate_index = frame.set_index("candidate_id")
    for a_value, b_value in itertools.combinations(frame.candidate_id, 2):
        a, b = str(a_value), str(b_value)
        na, nb = set(neighborhoods[a]), set(neighborhoods[b])
        intersection = len(na & nb)
        ra, rb = candidate_index.loc[a], candidate_index.loc[b]
        overlap_rows.append(
            {
                "candidate_a": a,
                "candidate_b": b,
                "intersection": intersection,
                "jaccard": intersection / len(na | nb),
                "absolute_reference_difference": abs(ra.u_reference - rb.u_reference),
                "absolute_curvature_difference": abs(ra.curvature_residual - rb.curvature_residual),
                "absolute_rank_shift_difference": abs(
                    ra.absolute_rank_shift - rb.absolute_rank_shift
                ),
                "same_candidate_task": ra.task_family == rb.task_family,
                "same_candidate_difficulty": ra.difficulty == rb.difficulty,
            }
        )
    overlap = pd.DataFrame(overlap_rows)
    degrees = [graph.degree(n) for n in graph if str(n).startswith("n:")]
    task_mixing = (
        pair[["candidate_id", "neighbor_id", "candidate_task", "neighbor_task"]]
        .drop_duplicates()
        .groupby(["candidate_task", "neighbor_task"])
        .size()
        .reset_index(name="pair_count")
    )
    difficulty_mixing = (
        pair[
            [
                "candidate_id",
                "neighbor_id",
                "candidate_difficulty",
                "neighbor_difficulty",
            ]
        ]
        .drop_duplicates()
        .groupby(["candidate_difficulty", "neighbor_difficulty"])
        .size()
        .reset_index(name="pair_count")
    )
    graph_summary = {
        **identity(),
        "candidate_nodes": 384,
        "unique_neighbor_nodes": len(degrees),
        "edges": graph.number_of_edges(),
        "neighbor_degree_distribution": {str(k): v for k, v in sorted(Counter(degrees).items())},
        "maximum_reuse": max(degrees),
        "connected_components": len(components),
        "component_sizes": components,
        "component_bootstrap_informative": len(components) >= 20
        and components[0] < graph.number_of_nodes() * 0.5,
        "component_bootstrap_reason": "Too few independent components or giant component"
        if not (len(components) >= 20 and components[0] < graph.number_of_nodes() * 0.5)
        else "Eligible",
        "overlapping_candidate_pairs": int((overlap.jaccard > 0).sum()),
        "candidate_pair_count": len(overlap),
        "zero_overlap_candidate_pairs": int((overlap.jaccard == 0).sum()),
        "candidate_pair_jaccard_quantiles": {
            str(q): float(overlap.jaccard.quantile(q)) for q in [0, 0.5, 0.75, 0.9, 0.95, 0.99, 1]
        },
        "edge_task_mixing": {
            f"{row.candidate_task}|{row.neighbor_task}": int(cast(Any, row.pair_count))
            for row in task_mixing.itertuples()
        },
        "edge_difficulty_mixing": {
            f"{row.candidate_difficulty}|{row.neighbor_difficulty}": int(cast(Any, row.pair_count))
            for row in difficulty_mixing.itertuples()
        },
        "overlap_associations": {
            col: safe_spearman(overlap.jaccard, overlap[col])[0]
            for col in [
                "absolute_reference_difference",
                "absolute_curvature_difference",
                "absolute_rank_shift_difference",
            ]
        }
        if len(overlap)
        else {},
    }
    p1 = _pair_regression(
        pair,
        "P1",
        "delta_ce ~ C(eta_name) + same_task + same_difficulty + C(candidate_task) "
        "+ C(neighbor_task) + C(candidate_difficulty) + C(neighbor_difficulty) "
        "+ C(eta_name):same_task",
    )
    p2 = _pair_regression(
        pair,
        "P2",
        "delta_ce ~ C(eta_name) + z_student_teacher_jsd + z_student_entropy "
        "+ z_ground_truth_loss + z_gradient_alignment + teacher_correct_diagnostic "
        "+ same_task + C(eta_name):z_student_teacher_jsd "
        "+ C(eta_name):z_gradient_alignment + C(eta_name):same_task",
    )
    regressions = pd.concat([p1, p2], ignore_index=True)
    valid = regressions.raw_p.notna()
    regressions.loc[valid, "holm_adjusted_p_within_pair_models"] = adjust_pvalues(
        regressions.loc[valid, "raw_p"].astype(float).tolist(), "holm"
    )
    se_ratios = regressions.two_way_to_conventional_se_ratio.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    graph_summary["two_way_vs_conventional_se_ratio"] = {
        "median": float(se_ratios.median()),
        "minimum": float(se_ratios.min()),
        "maximum": float(se_ratios.max()),
        "terms": len(se_ratios),
        "material_median_change_25_percent": bool(abs(float(se_ratios.median()) - 1) >= 0.25),
    }
    records = {
        "CURVATURE_SUMMARY": persist("CURVATURE_SUMMARY", summaries),
        "SAME_VS_CROSS_TASK": persist("SAME_VS_CROSS_TASK", same_cross),
        "SAME_VS_CROSS_TASK_STABILITY": persist("SAME_VS_CROSS_TASK_STABILITY", stability),
        "CROSS_TASK_TRANSFER": persist("CROSS_TASK_TRANSFER", transfer),
        "CROSS_DIFFICULTY_TRANSFER": persist("CROSS_DIFFICULTY_TRANSFER", diff_transfer),
        "NEIGHBOR_OVERLAP_PAIRS": persist("NEIGHBOR_OVERLAP_PAIRS", overlap),
        "PAIR_REGRESSION_RESULTS": persist("PAIR_REGRESSION_RESULTS", regressions),
    }
    write_json(ART / "NEIGHBOR_GRAPH_SUMMARY.json", graph_summary)
    summary = {
        **identity(),
        "timestamp": now(),
        "global_curvature": {
            "mean_residual": float(frame.curvature_residual.mean()),
            "median_abs_residual": float(frame.curvature_residual.abs().median()),
            "spearman_abs_curvature_rank_shift": safe_spearman(
                frame.curvature_residual.abs(), frame.absolute_rank_shift
            )[0],
        },
        "same_cross_stability": stability.to_dict("records"),
        "graph": graph_summary,
        "tables": records,
    }
    path = ART / "CURVATURE_DEPENDENCE_SUMMARY.json"
    write_json(path, summary)
    checkpoint(
        "AS-CP03_CURVATURE_DEPENDENCE_COMPLETE",
        {
            "curvature": True,
            "same_cross_task": True,
            "cross_task_matrix": len(transfer) == 64,
            "neighbor_graph": True,
            "two_way_clustered_analysis": True,
        },
        [path, ART / "NEIGHBOR_GRAPH_SUMMARY.json", *[Path(x["csv"]) for x in records.values()]],
    )
    return {
        "summary": summary,
        "tables": {
            "curvature": summaries,
            "same_cross": same_cross,
            "stability": stability,
            "transfer": transfer,
            "diff_transfer": diff_transfer,
            "overlap": overlap,
            "regressions": regressions,
        },
    }
