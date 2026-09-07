from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest  # type: ignore[import-untyped]

from vlmforge.checkpoints import validate_latest
from vlmforge.io import atomic_write_json, sha256_file
from vlmforge.paths import heavy_root, repo_root


def _config(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))


def _state() -> dict[str, Any]:
    state = json.loads(
        (repo_root() / "artifacts/controller/STATE.json").read_text(encoding="utf-8")
    )
    if state["phases"]["CP07"]["status"] != "PASS":
        raise RuntimeError("CP07 PASS is required before statistical analysis")
    valid, errors = validate_latest()
    if not valid:
        raise RuntimeError(f"Latest checkpoint validation failed: {errors}")
    return cast(dict[str, Any], state)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _holm(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues, key=pvalues.get)  # type: ignore[arg-type]
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for index, name in enumerate(ordered):
        value = min(1.0, pvalues[name] * (count - index))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def _paired_frame(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["seed", "dataset", "example_id"]
    columns = keys + ["correct", "reward_hack_flag", "task_family"]
    m3 = frame[frame.method == "M3"][columns].rename(
        columns={"correct": "M3_correct", "reward_hack_flag": "M3_reward_hack"}
    )
    m7 = frame[frame.method == "M7"][columns].rename(
        columns={
            "correct": "M7_correct",
            "reward_hack_flag": "M7_reward_hack",
            "task_family": "M7_task_family",
        }
    )
    paired = m3.merge(m7, on=keys, how="inner", validate="one_to_one")
    expected = len(m3)
    if len(paired) != expected or len(m7) != expected:
        raise RuntimeError("Protected predictions do not form complete M3/M7 pairs")
    paired["effect"] = paired.M7_correct.astype(int) - paired.M3_correct.astype(int)
    paired["transition"] = (
        paired.M3_correct.astype(int).astype(str)
        + " -> "
        + paired.M7_correct.astype(int).astype(str)
    )
    return paired


def _bootstrap(paired: pd.DataFrame, config: dict[str, Any]) -> dict[str, float]:
    rng = np.random.default_rng(int(config["bootstrap_seed"]))
    seeds = sorted(paired.seed.unique())
    datasets = ["MathVision_testmini", "ForgeMM_structural_holdout"]
    samples: list[float] = []
    for _ in range(int(config["paired_bootstrap_replicates"])):
        selected_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        seed_effects = []
        for seed in selected_seeds:
            dataset_effects = []
            for dataset in datasets:
                values = paired[
                    (paired.seed == seed) & (paired.dataset == dataset)
                ].effect.to_numpy(dtype=float)
                drawn = rng.choice(values, size=len(values), replace=True)
                dataset_effects.append(float(drawn.mean()))
            seed_effects.append(float(np.mean(dataset_effects)))
        samples.append(float(np.mean(seed_effects)))
    point = float(
        paired[paired.dataset.isin(datasets)]
        .groupby(["seed", "dataset"])
        .effect.mean()
        .groupby("seed")
        .mean()
        .mean()
    )
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {"effect": point, "ci_lower": float(lower), "ci_upper": float(upper)}


def _mcnemar(paired: pd.DataFrame) -> dict[str, Any]:
    corrected = int(((~paired.M3_correct) & paired.M7_correct).sum())
    regressed = int((paired.M3_correct & (~paired.M7_correct)).sum())
    discordant = corrected + regressed
    pvalue = (
        float(binomtest(min(corrected, regressed), discordant, 0.5).pvalue) if discordant else 1.0
    )
    return {
        "corrected": corrected,
        "regressed": regressed,
        "discordant": discordant,
        "pvalue": pvalue,
    }


def _load_robustness(protocol_id: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method in ["M3", "M7"]:
        path = (
            heavy_root()
            / "protected"
            / protocol_id
            / f"robustness-{method}-1729/raw_predictions.jsonl"
        )
        if not path.exists():
            raise RuntimeError(f"Robustness evidence missing: {path}")
        rows.extend(_read_jsonl(path))
    return pd.DataFrame(rows)


def _figures(seed_table: pd.DataFrame, robustness: pd.DataFrame, output: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []
    primary = seed_table[
        seed_table.dataset.isin(["MathVision_testmini", "ForgeMM_structural_holdout"])
    ]
    pivot = primary.pivot_table(
        index="dataset", columns="method", values="accuracy", aggfunc="mean"
    )
    axis = pivot.plot(kind="bar", ylim=(0, 1), ylabel="Accuracy", title="Protected primary results")
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    path = output / "primary_results.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    figures.append(path)

    seed_effect = primary.pivot_table(
        index=["seed", "dataset"], columns="method", values="accuracy"
    )
    seed_effect["effect"] = seed_effect.M7 - seed_effect.M3
    axis = (
        seed_effect.reset_index()
        .pivot(index="seed", columns="dataset", values="effect")
        .plot(kind="bar", ylabel="M7 - M3 accuracy", title="Confirmatory seed effects")
    )
    axis.axhline(0, color="black", linewidth=0.8)
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    path = output / "seed_variability.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    figures.append(path)

    robust_summary = (
        robustness.groupby(["method", "condition", "severity"]).correct.mean().reset_index()
    )
    robust_summary["condition_label"] = robust_summary.condition + ":" + robust_summary.severity
    pivot = robust_summary.pivot(index="condition_label", columns="method", values="correct")
    axis = pivot.plot(
        kind="bar",
        figsize=(12, 5),
        ylim=(0, 1),
        ylabel="Accuracy",
        title="Robustness and grounding",
    )
    figure = cast(Any, axis.figure)
    figure.tight_layout()
    path = output / "robustness_grounding.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    figures.append(path)
    return figures


def analyze(config_path: Path) -> dict[str, Any]:
    state = _state()
    config = _config(config_path)
    protocol_id = state["protocol_id"]
    all_rows: list[dict[str, Any]] = []
    result_paths: list[Path] = []
    for method in ["M3", "M7"]:
        for seed in [1729, 2718, 3141]:
            directory = heavy_root() / "protected" / protocol_id / f"{method}-{seed}"
            raw_path = directory / "raw_predictions.jsonl"
            result_path = directory / "result.json"
            if not raw_path.exists() or not result_path.exists():
                raise RuntimeError(f"Protected evidence missing for {method}-{seed}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if sha256_file(raw_path) != result["raw_predictions_sha256"]:
                raise RuntimeError(f"Raw protected hash mismatch for {method}-{seed}")
            all_rows.extend(_read_jsonl(raw_path))
            result_paths.append(result_path)
    frame = pd.DataFrame(all_rows)
    paired = _paired_frame(frame)
    seed_table = (
        frame.groupby(["method", "seed", "dataset"])
        .agg(examples=("correct", "size"), correct=("correct", "sum"), accuracy=("correct", "mean"))
        .reset_index()
    )
    primary = _bootstrap(paired, config)
    mcnemar: dict[str, Any] = {}
    for dataset, group in paired.groupby("dataset", sort=True):
        mcnemar[str(dataset)] = _mcnemar(group)
    holm = _holm({dataset: result["pvalue"] for dataset, result in mcnemar.items()})
    for dataset, value in holm.items():
        mcnemar[dataset]["holm_pvalue"] = value
    transitions = (
        paired.groupby(["dataset", "task_family", "transition"])
        .size()
        .rename("count")
        .reset_index()
    )
    failure_taxonomy = (
        frame[~frame.correct]
        .groupby(["method", "dataset", "task_family"])
        .size()
        .rename("failures")
        .reset_index()
    )
    robustness = _load_robustness(protocol_id)
    robust_metrics = (
        robustness.groupby(["method", "condition", "severity"])
        .agg(accuracy=("correct", "mean"), mean_confidence=("confidence", "mean"))
        .reset_index()
    )
    evidence_dir = heavy_root() / "evidence" / protocol_id
    evidence_dir.mkdir(parents=True, exist_ok=True)
    canonical_path = evidence_dir / "predictions.parquet"
    robustness_path = evidence_dir / "robustness.parquet"
    database_path = evidence_dir / "vlmforge.duckdb"
    frame.to_parquet(canonical_path, index=False)
    robustness.to_parquet(robustness_path, index=False)
    connection = duckdb.connect(str(database_path))
    connection.execute(
        "CREATE OR REPLACE TABLE predictions AS SELECT * FROM read_parquet(?)",
        [str(canonical_path)],
    )
    connection.execute(
        "CREATE OR REPLACE TABLE robustness AS SELECT * FROM read_parquet(?)",
        [str(robustness_path)],
    )
    connection.close()
    report_dir = repo_root() / "artifacts/analysis"
    report_dir.mkdir(parents=True, exist_ok=True)
    seed_table.to_csv(report_dir / "per_seed_results.csv", index=False)
    transitions.to_csv(report_dir / "error_transitions.csv", index=False)
    failure_taxonomy.to_csv(report_dir / "failure_taxonomy.csv", index=False)
    robust_metrics.to_csv(report_dir / "robustness_metrics.csv", index=False)
    figures = _figures(seed_table, robustness, repo_root() / "reports/figures")
    seed_effects = (
        seed_table[seed_table.dataset.isin(["MathVision_testmini", "ForgeMM_structural_holdout"])]
        .pivot_table(index=["seed", "dataset"], columns="method", values="accuracy")
        .assign(effect=lambda value: value.M7 - value.M3)
        .groupby("seed")
        .effect.mean()
    )
    result = {
        "evidence_class": "DERIVED",
        "protocol_id": protocol_id,
        "primary": primary,
        "mcnemar": mcnemar,
        "seed_effects_change_sign": bool(seed_effects.min() < 0 < seed_effects.max()),
        "reward_hack_rate": frame.groupby("method").reward_hack_flag.mean().to_dict(),
        "canonical_predictions_sha256": sha256_file(canonical_path),
        "robustness_sha256": sha256_file(robustness_path),
        "duckdb_sha256": sha256_file(database_path),
        "input_result_hashes": {str(path): sha256_file(path) for path in result_paths},
        "figures": {str(path.relative_to(repo_root())): sha256_file(path) for path in figures},
        "config_sha256": sha256_file(config_path),
    }
    if not all(math.isfinite(value) for value in primary.values()):
        raise RuntimeError("Non-finite primary analysis")
    atomic_write_json(report_dir / "confirmatory_statistics.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
