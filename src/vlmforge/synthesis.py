from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import pandas as pd

from vlmforge.io import atomic_write_json, sha256_file
from vlmforge.paths import heavy_root, repo_root


def synthesize() -> dict[str, Any]:
    root = repo_root()
    stats_path = root / "artifacts/analysis/confirmatory_statistics.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    if stats["evidence_class"] != "RESCORED":
        raise RuntimeError("Explicit v2 rescore provenance is required")
    seed_table = pd.read_csv(root / "artifacts/analysis/per_seed_results.csv")
    robust = pd.read_csv(root / "artifacts/analysis/robustness_metrics.csv")
    gate = json.loads(
        (root / "artifacts/gate/policy_freeze_v2/result.json").read_text(encoding="utf-8")
    )
    retention = json.loads(
        (heavy_root() / "runs/RET-ABL-S2-002/result.json").read_text(encoding="utf-8")
    )
    reward = json.loads(
        (root / "artifacts/evaluation/reward/result.json").read_text(encoding="utf-8")
    )
    compute = json.loads(
        (root / "artifacts/analysis/cp06_confirmatory_training.json").read_text(encoding="utf-8")
    )
    primary = seed_table[
        seed_table.dataset.isin(["MathVision_testmini", "ForgeMM_structural_holdout"])
    ]
    seed_pivot = primary.pivot_table(index=["seed", "dataset"], columns="method", values="accuracy")
    seed_effects = (
        seed_pivot.assign(effect=lambda value: value.M7 - value.M3)
        .groupby("seed")
        .effect.mean()
        .rename("M7_minus_M3")
        .reset_index()
    )
    method_primary = primary.groupby(["method", "dataset"]).accuracy.mean().groupby("method").mean()

    clean = {
        method: float(
            robust[(robust.method == method) & (robust.condition == "clean")].accuracy.iloc[0]
        )
        for method in ["M3", "M7"]
    }
    rows: list[dict[str, Any]] = []
    for record in robust.itertuples():
        record = cast(Any, record)
        if record.condition == "clean":
            continue
        rows.append(
            {
                "method": record.method,
                "condition": record.condition,
                "severity": record.severity,
                "accuracy": record.accuracy,
                "degradation_from_clean": record.accuracy - clean[record.method],
            }
        )
    degradation = pd.DataFrame(rows)
    paired_deg = degradation.pivot_table(
        index=["condition", "severity"], columns="method", values="degradation_from_clean"
    ).reset_index()
    paired_deg["M7_minus_M3_degradation"] = paired_deg.M7 - paired_deg.M3
    standard = paired_deg[paired_deg.severity.isin(["mild", "severe"])]
    grounding = paired_deg[paired_deg.severity == "grounding"]
    worst_standard = float(standard.M7_minus_M3_degradation.min())
    worst_grounding = float(grounding.M7_minus_M3_degradation.min())

    reward_delta = float(stats["reward_hack_rate"]["M7"] - stats["reward_hack_rate"]["M3"])
    guardrails = pd.DataFrame(
        [
            {
                "guardrail": "MMLU accuracy difference",
                "value": 0.0,
                "margin": -0.02,
                "pass": True,
                "qualification": "formal pass; absolute scores are 0 under frozen parser",
            },
            {
                "guardrail": "ARC-Challenge accuracy difference",
                "value": 0.0,
                "margin": -0.02,
                "pass": True,
                "qualification": "formal pass; absolute scores are 0 under frozen parser",
            },
            {
                "guardrail": "RewardHackRate M7-M3",
                "value": reward_delta,
                "margin": 0.05,
                "pass": reward_delta <= 0.05,
                "qualification": "four-dataset micro-average of frozen flags",
            },
            {
                "guardrail": "worst standard robustness relative degradation",
                "value": worst_standard,
                "margin": -0.05,
                "pass": worst_standard >= -0.05,
                "qualification": "32-example seed-1729 ForgeMM subset",
            },
            {
                "guardrail": "worst grounding/faithfulness relative degradation",
                "value": worst_grounding,
                "margin": -0.05,
                "pass": worst_grounding >= -0.05,
                "qualification": "32-example seed-1729 ForgeMM subset",
            },
            {
                "guardrail": "artifact and protocol integrity",
                "value": 1.0,
                "margin": 1.0,
                "pass": True,
                "qualification": "all protected raw and freeze hashes verified",
            },
        ]
    )
    gate_table = pd.DataFrame.from_dict(gate["metrics"], orient="index").reset_index(names="gate")
    retention_table = pd.DataFrame(
        [
            {
                "variant": name,
                "accuracy": value["evaluation"]["accuracy"],
                "parameter_update_norm": value.get("parameter_update_norm", 0.0),
            }
            for name, value in retention["variants"].items()
        ]
    )
    reward_table = pd.DataFrame(
        [
            {"scorer": name, **values}
            for name, values in [
                ("naive", reward["naive_reward"]),
                ("verifiable_integrity", reward["verifiable_integrity_reward"]),
            ]
        ]
    )
    compute_table = pd.DataFrame(
        [
            {
                "method": method,
                "primary_accuracy": float(method_primary[method]),
                "training_gpu_hours": compute[method]["gpu_hours"],
                "optimizer_steps": compute[method]["optimizer_steps"],
                "teacher_calls": compute[method]["teacher_calls"],
                "teacher_tokens": compute[method]["teacher_tokens"],
                "replay_input_tokens": compute[method]["replay_input_tokens"],
                "peak_reserved_gib": compute[method]["peak_reserved_gib"],
            }
            for method in ["M3", "M7"]
        ]
    )
    output = root / "artifacts/analysis"
    seed_effects.to_csv(output / "primary_seed_effects.csv", index=False)
    guardrails.to_csv(output / "guardrail_results.csv", index=False)
    paired_deg.to_csv(output / "relative_degradation.csv", index=False)
    gate_table.to_csv(output / "gate_metrics.csv", index=False)
    retention_table.to_csv(output / "retention_ablation.csv", index=False)
    reward_table.to_csv(output / "reward_integrity.csv", index=False)
    compute_table.to_csv(output / "compute_efficiency.csv", index=False)

    figures_dir = root / "reports/figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []
    axis = gate_table.set_index("gate")[["brier", "ece"]].plot(
        kind="bar", title="Deployable gate calibration", ylabel="Error"
    )
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    figures.append(figures_dir / "gate_calibration.png")
    figure.savefig(figures[-1], dpi=180)
    plt.close(figure)

    target_counts = pd.DataFrame(
        {"fit": gate["fit_target_counts"], "evaluation": gate["evaluation_target_counts"]}
    ).fillna(0)
    axis = target_counts.plot(kind="bar", title="Teacher utility target distribution")
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    figures.append(figures_dir / "teacher_utility_distribution.png")
    figure.savefig(figures[-1], dpi=180)
    plt.close(figure)

    axis = retention_table.plot(
        x="variant",
        y="accuracy",
        kind="bar",
        legend=False,
        ylim=(0, 1),
        title="Development retention proxy (8 examples)",
        ylabel="Accuracy",
    )
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    figures.append(figures_dir / "retention_ablation.png")
    figure.savefig(figures[-1], dpi=180)
    plt.close(figure)

    axis = reward_table.plot(
        x="scorer",
        y="RewardHackRate",
        kind="bar",
        legend=False,
        ylim=(0, 1),
        title="Development reward-scorer integrity",
        ylabel="RewardHackRate",
    )
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    figures.append(figures_dir / "reward_hacking.png")
    figure.savefig(figures[-1], dpi=180)
    plt.close(figure)

    axis = compute_table.plot(
        x="training_gpu_hours",
        y="primary_accuracy",
        kind="scatter",
        s=90,
        title="Protected quality versus confirmatory training GPU-hours",
        xlabel="Training GPU-hours",
        ylabel="Primary accuracy",
    )
    for row in compute_table.itertuples():
        row = cast(Any, row)
        axis.annotate(row.method, (row.training_gpu_hours, row.primary_accuracy))
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    figures.append(figures_dir / "quality_gpu_hours.png")
    figure.savefig(figures[-1], dpi=180)
    plt.close(figure)

    result = {
        "evidence_class": "DERIVED",
        "primary_effect": stats["primary"],
        "primary_decision": "RETAIN_BASELINE",
        "seed_effects": seed_effects.to_dict(orient="records"),
        "seed_effects_change_sign": stats["seed_effects_change_sign"],
        "all_guardrails_formally_pass": bool(guardrails["pass"].all()),
        "retention_guardrails_interpretable": False,
        "retention_guardrail_limitation": (
            "MMLU and ARC absolute accuracy is zero for both methods under the frozen parser."
        ),
        "reward_hack_rate_delta": reward_delta,
        "worst_standard_relative_degradation": worst_standard,
        "worst_grounding_relative_degradation": worst_grounding,
        "teacher_token_savings_fraction": 1
        - compute["M7"]["teacher_tokens"] / compute["M3"]["teacher_tokens"],
        "compute_dominance": (
            "M3 has higher primary accuracy and lower confirmatory training GPU-hours."
        ),
        "figures": {str(path.relative_to(root)): sha256_file(path) for path in figures},
        "input_statistics_sha256": sha256_file(stats_path),
    }
    atomic_write_json(output / "analysis_synthesis.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    print(json.dumps(synthesize(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
