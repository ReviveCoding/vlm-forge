# mypy: disable-error-code=import-untyped

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from vlmforge.v33_analysis.constants import FIGURES, MATERIAL
from vlmforge.v33_analysis.io import sha256_file
from vlmforge.v33_analysis.modeling import PROXIES

TASKS = [
    "geometry",
    "charts",
    "tables",
    "ocr",
    "counting",
    "spatial_relations",
    "transformations",
    "diagram_reasoning",
]
PALETTE: Any = plt.get_cmap("tab10")
COLORS = dict(zip(TASKS, PALETTE.colors[: len(TASKS)], strict=True))


def _save(fig: Any, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _heatmap(
    frame: pd.DataFrame,
    index: str,
    columns: str,
    value: str,
    title: str,
    name: str,
    cmap: str = "coolwarm",
) -> Path:
    pivot = frame.pivot(index=index, columns=columns, values=value)
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set(title=title, xlabel=columns.replace("_", " "), ylabel=index.replace("_", " "))
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            value_ = pivot.iloc[i, j]
            if pd.notna(value_):
                number = float(cast(Any, value_))
                ax.text(j, i, f"{number:.3g}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, shrink=0.8)
    return _save(fig, name)


def create_figures(
    frame: pd.DataFrame,
    core: dict[str, pd.DataFrame],
    dependence: dict[str, pd.DataFrame],
    modeling: dict[str, pd.DataFrame],
) -> dict[str, str]:
    paths: list[Path] = []
    fig, ax = plt.subplots(figsize=(7, 6))
    for task_value, g in frame.groupby("task_family"):
        task = str(task_value)
        ax.scatter(g.u_small, g.u_reference, s=18, alpha=0.7, label=task, color=COLORS[task])
    lo = min(frame.u_small.min(), frame.u_reference.min())
    hi = max(frame.u_small.max(), frame.u_reference.max())
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.7, ls="--", label="equal response")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set(
        xlabel="Utility at eta 0.01",
        ylabel="Utility at eta 0.02",
        title="Cross-scale utility by task (N=384)",
    )
    ax.legend(fontsize=7, ncol=2)
    paths.append(_save(fig, "01_global_eta_scatter_by_task.png"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    for ax, (difficulty, g) in zip(axes, frame.groupby("difficulty"), strict=True):
        ax.scatter(g.u_small, g.u_reference, s=14, alpha=0.65)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.set_title(f"{difficulty} (N={len(g)})")
    axes[0].set_ylabel("Utility at eta 0.02")
    axes[1].set_xlabel("Utility at eta 0.01")
    paths.append(_save(fig, "02_eta_scatter_by_difficulty.png"))
    eligible = core["slices"][
        (core["slices"].dimension.isin(["task_family", "difficulty", "same_task_zero_vs_yes"]))
        & core["slices"].spearman.notna()
    ].sort_values("spearman")
    fig, ax = plt.subplots(figsize=(8, 7))
    y = np.arange(len(eligible))
    ax.errorbar(
        eligible.spearman,
        y,
        xerr=[
            np.maximum(eligible.spearman - eligible.spearman_bootstrap_low, 0),
            np.maximum(eligible.spearman_bootstrap_high - eligible.spearman, 0),
        ],
        fmt="o",
        capsize=2,
    )
    ax.axvline(0.5, color="darkred", ls="--", label="archived threshold")
    ax.set_yticks(y, eligible.slice)
    ax.set(
        xlabel="Post-hoc cross-scale Spearman (95% candidate bootstrap)",
        title="Slice stability; intervals are descriptive",
    )
    ax.legend()
    paths.append(_save(fig, "03_slice_spearman_forest.png"))
    paths.append(
        _heatmap(
            core["task_diff"],
            "task_family",
            "difficulty",
            "spearman",
            "Task x difficulty cross-scale Spearman",
            "04_task_difficulty_spearman_heatmap.png",
        )
    )
    exact = core["slices"][core["slices"].dimension == "same_task_neighbor_count"].sort_values(
        "value"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(exact.value, exact.spearman, color="steelblue")
    axes[0].axhline(0.5, color="darkred", ls="--")
    axes[0].set(xlabel="Same-task neighbors", ylabel="Spearman", title="Rank stability")
    axes[1].bar(exact.value, exact.sign_agreement, color="slategray")
    axes[1].set(xlabel="Same-task neighbors", ylabel="Sign agreement", title="Sign stability")
    paths.append(_save(fig, "05_same_task_neighbor_stability.png"))
    trans = (
        core["transitions"]
        .pivot(index="from", columns="to", values="count")
        .reindex(
            index=["positive", "neutral", "harmful"], columns=["positive", "neutral", "harmful"]
        )
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(trans, cmap="Blues")
    ax.set_xticks(range(3), trans.columns)
    ax.set_yticks(range(3), trans.index)
    ax.set(
        xlabel="eta 0.02", ylabel="eta 0.01", title="Material-state transitions (threshold 0.001)"
    )
    for i in range(3):
        for j in range(3):
            count = int(trans.to_numpy(dtype=float)[i, j])
            ax.text(j, i, str(count), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    paths.append(_save(fig, "06_sign_transition_heatmap.png"))
    fig, ax = plt.subplots(figsize=(7, 4))
    for direction, g in core["topk"].groupby("direction"):
        ax.plot(g.fraction, g.jaccard, marker="o", label=direction)
    ax.set(
        xlabel="Selection fraction",
        ylabel="Jaccard overlap",
        title="Top/bottom selection stability",
    )
    ax.legend()
    paths.append(_save(fig, "07_topk_overlap_curves.png"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(frame.rank_shift, bins=35, color="steelblue")
    ax.axvline(0, color="black", lw=0.7)
    ax.set(
        xlabel="Reference rank minus small-scale rank",
        ylabel="Candidates",
        title="Cross-scale rank shifts",
    )
    paths.append(_save(fig, "08_rank_shift_distribution.png"))
    leave = core["leave_slice"][core["leave_slice"].dimension == "task_family"].sort_values(
        "rho_without_slice"
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(leave.removed_slice, leave.rho_without_slice)
    ax.axvline(0.4869589451, color="black", label="full sample")
    ax.axvline(0.5, color="darkred", ls="--", label="archived threshold")
    ax.set(
        xlabel="Spearman after removing task", title="Leave-one-task-out localization (post-hoc)"
    )
    ax.legend()
    paths.append(_save(fig, "09_leave_one_task_out_rho.png"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(frame.curvature_residual, bins=45, color="slategray")
    ax.axvline(0, color="black", lw=0.7)
    ax.set(xlabel="u(0.02) - 2u(0.01)", ylabel="Candidates", title="Two-scale curvature residual")
    paths.append(_save(fig, "10_curvature_distribution.png"))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(frame.student_teacher_jsd, frame.curvature_residual, s=16, alpha=0.55)
    ax.set_xscale("symlog", linthresh=1e-5)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set(
        xlabel="Student-teacher JSD",
        ylabel="Curvature residual",
        title="Curvature versus disagreement",
    )
    paths.append(_save(fig, "11_curvature_vs_jsd.png"))
    fig, ax = plt.subplots(figsize=(10, 5))
    groups = [frame[frame.task_family == t].curvature_residual for t in TASKS]
    ax.boxplot(groups, tick_labels=TASKS, showfliers=True)
    ax.tick_params(axis="x", rotation=35)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set(ylabel="Curvature residual", title="Two-scale curvature by task")
    paths.append(_save(fig, "12_curvature_by_task.png"))
    paths.append(
        _heatmap(
            dependence["transfer"],
            "candidate_task",
            "neighbor_task",
            "mean_delta_reference",
            "Candidate-to-neighbor transfer at eta 0.02",
            "13_cross_task_transfer_reference.png",
        )
    )
    paths.append(
        _heatmap(
            dependence["transfer"],
            "candidate_task",
            "neighbor_task",
            "scale_response_difference",
            "Transfer curvature: u(0.02)-2u(0.01)",
            "14_cross_task_scale_change.png",
        )
    )
    paths.append(
        _heatmap(
            dependence["diff_transfer"],
            "candidate_difficulty",
            "neighbor_difficulty",
            "mean_delta_reference",
            "Difficulty transfer at eta 0.02",
            "15_difficulty_transfer.png",
        )
    )
    degree = []
    for n, count in json.loads(
        (
            Path(__file__).parents[3]
            / "artifacts/v3.3-analysis-supplement/NEIGHBOR_GRAPH_SUMMARY.json"
        ).read_text()
    )["neighbor_degree_distribution"].items():
        degree += [int(n)] * int(count)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(degree, bins=np.arange(0.5, max(degree) + 1.5).tolist(), color="steelblue")
    ax.set(
        xlabel="Candidate neighborhoods using a row",
        ylabel="Neighbor rows",
        title="Shared-neighbor reuse",
    )
    paths.append(_save(fig, "16_neighbor_reuse_distribution.png"))
    overlap = dependence["overlap"]
    binned = (
        overlap.groupby("intersection")
        .absolute_reference_difference.agg(["mean", "count"])
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(binned.intersection, binned["mean"], marker="o")
    ax.set(
        xlabel="Shared neighbors between candidate pair",
        ylabel="Mean absolute reference-utility difference",
        title="Neighborhood overlap and utility similarity",
    )
    paths.append(_save(fig, "17_neighbor_overlap_vs_utility_similarity.png"))
    overall = modeling["proxies"][modeling["proxies"].dimension == "overall"].set_index("proxy")
    matrix = overall[
        [
            "spearman_u_reference",
            "association_curvature_spearman",
            "association_absolute_rank_shift_spearman",
        ]
    ]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(
        range(3), ["u reference", "curvature", "absolute rank shift"], rotation=25, ha="right"
    )
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set_title("Proxy rank associations")
    for i in range(len(matrix)):
        for j in range(3):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    paths.append(_save(fig, "18_proxy_correlation_heatmap.png"))
    harmful_y = (frame.u_reference <= -MATERIAL).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for proxy in PROXIES:
        score = frame[proxy].astype(float).to_numpy()
        fpr, tpr, _ = roc_curve(harmful_y, score)
        precision, recall, _ = precision_recall_curve(harmful_y, score)
        axes[0].plot(fpr, tpr, label=proxy)
        axes[1].plot(recall, precision, label=proxy)
    axes[0].plot([0, 1], [0, 1], color="gray", ls="--")
    axes[0].set(
        xlabel="False-positive rate", ylabel="True-positive rate", title="Raw-orientation ROC"
    )
    axes[1].axhline(harmful_y.mean(), color="gray", ls="--")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Raw-orientation PR")
    axes[1].legend(fontsize=6, bbox_to_anchor=(1.02, 1))
    paths.append(_save(fig, "19_proxy_harmful_roc_pr.png"))
    justified_targets = set(
        modeling["models"].loc[
            (modeling["models"].split == "test_once")
            & modeling["models"].selected
            & modeling["models"].meaningfully_above_null.fillna(False),
            "target",
        ]
    )
    if justified_targets:
        predictions = modeling["predictions"]
        targets = sorted(justified_targets)
        fig, axes_value = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4))
        axes_list = np.atleast_1d(axes_value).tolist()
        for axis, target in zip(axes_list, targets, strict=True):
            subset = predictions[predictions.target == target]
            axis.scatter(subset.observed, subset.prediction, s=22, alpha=0.7)
            axis.set(
                xlabel="Observed test target",
                ylabel="Selected-model test prediction",
                title=f"{target} (N={len(subset)})",
            )
        paths.append(_save(fig, "20_explanatory_model_predictions.png"))
    material = core["material"].sort_values("threshold")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(material.threshold, material.spearman, marker="o", label="Spearman")
    axes[0].plot(material.threshold, material.kendall_tau_b, marker="s", label="Kendall tau-b")
    axes[0].axhline(0.5, color="darkred", ls="--", label="archived rho threshold (reference only)")
    axes[0].legend(fontsize=7)
    axes[0].set(
        xlabel="Post-hoc absolute-utility exclusion threshold",
        ylabel="Association",
        title="Near-zero sensitivity",
    )
    axes[1].plot(material.threshold, material.retained_n, marker="o")
    axes[1].set(xlabel="Threshold", ylabel="Retained candidates", title="Sensitivity sample size")
    paths.append(_save(fig, "21_materiality_sensitivity.png"))
    stability = dependence["stability"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(stability))
    width = 0.25
    ax.bar(x - width, stability.spearman, width, label="Spearman")
    ax.bar(x, stability.kendall_tau_b, width, label="Kendall tau-b")
    ax.bar(x + width, stability.sign_agreement, width, label="Sign agreement")
    ax.set_xticks(x, stability.component)
    ax.set(title="Same-task versus cross-task stability", ylim=(-0.1, 1))
    ax.legend()
    paths.append(_save(fig, "22_same_vs_cross_task_stability.png"))
    return {path.name: sha256_file(path) for path in paths}
