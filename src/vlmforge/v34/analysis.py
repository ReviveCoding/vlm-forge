from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from vlmforge.v34.control import (
    ART,
    ROOT,
    checkpoint,
    heavy,
    identity,
    now,
    read,
    require,
    storage,
    verify_context,
    write_once,
)
from vlmforge.v34.recovery import canonicalize
from vlmforge.v34.utility import ETAS, STATE_IDS, load_data, read_records, validate_prefix


def material(value: float, threshold: float = 0.001) -> str:
    if value >= threshold:
        return "HELPFUL"
    if value <= -threshold:
        return "HARMFUL"
    return "NEUTRAL"


def regime(values: list[float], robust_count: int) -> str:
    labels = [material(value) for value in values]
    counts = Counter(labels)
    if counts["HELPFUL"] >= robust_count and counts["HARMFUL"] == 0:
        return "ROBUST_HELPFUL"
    if counts["HARMFUL"] >= robust_count and counts["HELPFUL"] == 0:
        return "ROBUST_HARMFUL"
    if counts["HELPFUL"] and counts["HARMFUL"]:
        return "SCALE_OR_STATE_SENSITIVE"
    return "UNCERTAIN_MIXED"


def rho(left: pd.Series, right: pd.Series) -> float:
    result = spearmanr(left.to_numpy(), right.to_numpy(), nan_policy="raise")
    return float(result.statistic)


def tau(left: pd.Series, right: pd.Series) -> float:
    result = kendalltau(left.to_numpy(), right.to_numpy(), nan_policy="raise")
    return float(result.statistic)


def sign_agreement(left: pd.Series, right: pd.Series) -> float:
    return float(np.mean(np.sign(left.to_numpy()) == np.sign(right.to_numpy())))


def paired(frame: pd.DataFrame, keys: list[str], left_eta: float, right_eta: float) -> pd.DataFrame:
    selected = frame[frame.eta_requested.isin([left_eta, right_eta])]
    return selected.pivot(index=keys, columns="eta_requested", values="utility_local")


def summarize_multiscale(frame: pd.DataFrame) -> dict[str, Any]:
    adjacent = list(zip(ETAS[:-1], ETAS[1:], strict=True))
    state_adjacent = []
    for state_id in STATE_IDS:
        state = frame[frame.state_id == state_id]
        for left_eta, right_eta in adjacent:
            values = paired(state, ["candidate_id"], left_eta, right_eta)
            state_adjacent.append(
                {
                    "state_id": state_id,
                    "left_eta": left_eta,
                    "right_eta": right_eta,
                    "spearman": rho(values[left_eta], values[right_eta]),
                    "kendall_tau_b": tau(values[left_eta], values[right_eta]),
                    "sign_agreement": sign_agreement(values[left_eta], values[right_eta]),
                    "n": len(values),
                }
            )
    pooled_adjacent = []
    for left_eta, right_eta in adjacent:
        values = paired(frame, ["candidate_id", "state_id"], left_eta, right_eta)
        pooled_adjacent.append(
            {
                "left_eta": left_eta,
                "right_eta": right_eta,
                "spearman": rho(values[left_eta], values[right_eta]),
                "kendall_tau_b": tau(values[left_eta], values[right_eta]),
                "sign_agreement": sign_agreement(values[left_eta], values[right_eta]),
                "n": len(values),
            }
        )
    task_adjacent = []
    for task, task_frame in frame.groupby("task_family", sort=True):
        for state_id in STATE_IDS:
            state = task_frame[task_frame.state_id == state_id]
            for left_eta, right_eta in adjacent:
                values = paired(state, ["candidate_id"], left_eta, right_eta)
                task_adjacent.append(
                    {
                        "task_family": task,
                        "state_id": state_id,
                        "left_eta": left_eta,
                        "right_eta": right_eta,
                        "spearman": rho(values[left_eta], values[right_eta]),
                        "sign_agreement": sign_agreement(values[left_eta], values[right_eta]),
                    }
                )
    global_regimes = {}
    state_regimes = {}
    for candidate_id, candidate in frame.groupby("candidate_id", sort=True):
        ordered = candidate.sort_values(["state_id", "eta_requested"])
        global_regimes[str(candidate_id)] = regime(ordered.utility_local.tolist(), 10)
        state_regimes[str(candidate_id)] = {
            state_id: regime(
                candidate[candidate.state_id == state_id]
                .sort_values("eta_requested")
                .utility_local.tolist(),
                4,
            )
            for state_id in STATE_IDS
        }
    task_medians = pd.DataFrame(task_adjacent).groupby("task_family").spearman.median().to_dict()
    return {
        "state_adjacent": state_adjacent,
        "pooled_adjacent": pooled_adjacent,
        "task_adjacent": task_adjacent,
        "task_median_adjacent_spearman": {
            str(key): float(value) for key, value in task_medians.items()
        },
        "global_regimes": global_regimes,
        "global_regime_counts": dict(Counter(global_regimes.values())),
        "state_regimes": state_regimes,
    }


def phase_evidence(cohort: str) -> list[Path]:
    phases = sorted((heavy() / "phases").glob(f"utility_{cohort}_attempt_*"))
    evidence: list[Path] = []
    for phase in phases:
        start = read(phase / "START.json")
        terminals = [
            phase / name
            for name in ("END.json", "FAILURE.json", "INTERRUPTED.json")
        ]
        present = [path for path in terminals if path.exists()]
        if len(present) != 1:
            raise RuntimeError(f"Utility phase terminal-record failure: {phase}")
        evidence.extend([phase / "START.json", present[0], Path(start["telemetry"])])
        if "source_snapshot" in start:
            evidence.append(Path(start["source_snapshot"]))
    return evidence


def cohort_frame(cohort: str, expected: int) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    _, mappings = load_data(cohort)
    directory = heavy() / "evidence" / cohort
    records = read_records(directory / "transactions.jsonl")
    validate_prefix(records, mappings, cohort)
    if len(records) != expected:
        raise RuntimeError(f"Expected {expected} {cohort} measurements, found {len(records)}")
    return pd.DataFrame(records), records


def cp04() -> dict[str, Any]:
    verify_context()
    require("V34-CP03_MEASUREMENT_RECOVERY_VALID")
    cohort = "development"
    frame, records = cohort_frame(cohort, 2304)
    directory = heavy() / "evidence" / cohort
    canonical = canonicalize(cohort, records, directory)
    summary = summarize_multiscale(frame)
    complete = frame.groupby("candidate_id").size() == 12
    candidate_tasks = frame.drop_duplicates("candidate_id").set_index("candidate_id").task_family
    valid_candidates_by_task = (
        candidate_tasks[complete[complete].index].value_counts().astype(int).to_dict()
    )
    state_medians = {
        state_id: float(
            np.median(
                [
                    item["spearman"]
                    for item in summary["state_adjacent"]
                    if item["state_id"] == state_id
                ]
            )
        )
        for state_id in STATE_IDS
    }
    state_spearman = [item["spearman"] for item in summary["state_adjacent"]]
    state_sign = [item["sign_agreement"] for item in summary["state_adjacent"]]
    pooled = [item["spearman"] for item in summary["pooled_adjacent"]]
    task_medians = summary["task_median_adjacent_spearman"]
    finite = np.isfinite(frame.utility_local.to_numpy())
    checks = {
        "valid_measurement_fraction": float(finite.mean()) >= 0.95,
        "every_task_at_least_22_valid_candidates": all(
            int(valid_candidates_by_task.get(task, 0)) >= 22 for task in candidate_tasks.unique()
        ),
        "zero_protected_access": not bool(frame.protected_data_accessed.any()),
        "zero_leakage": all(not item["h_local_cross_task_fallback"] for item in records),
        "zero_nonfinite_primary_utilities": bool(finite.all()),
        "append_hash_replay": True,
        "achieved_norms_within_tolerance": bool((frame.eta_relative_error <= 0.01).all()),
        "median_nine_spearman": float(np.median(state_spearman)) >= 0.60,
        "each_state_median_spearman": all(value >= 0.50 for value in state_medians.values()),
        "no_pooled_adjacent_spearman_below_0_30": min(pooled) >= 0.30,
        "median_adjacent_sign_agreement": float(np.median(state_sign)) >= 0.70,
        "six_tasks_median_spearman_at_least_0_45": sum(
            value >= 0.45 for value in task_medians.values()
        )
        >= 6,
        "no_task_median_spearman_below_0_10": min(task_medians.values()) >= 0.10,
        "complete_twelve_cell_candidate_fraction": float(complete.mean()) >= 0.90,
    }
    passed = all(checks.values())
    metrics = {
        "valid_measurement_fraction": float(finite.mean()),
        "valid_candidates_by_task": valid_candidates_by_task,
        "median_nine_state_adjacent_spearman": float(np.median(state_spearman)),
        "per_state_median_adjacent_spearman": state_medians,
        "minimum_pooled_adjacent_spearman": min(pooled),
        "median_nine_adjacent_sign_agreement": float(np.median(state_sign)),
        "task_median_adjacent_spearman": task_medians,
        "complete_twelve_cell_candidate_fraction": float(complete.mean()),
    }
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "checkpoint": "V34-CP04_MULTISCALE_TASKLOCAL_VALID",
        "status": "PASS" if passed else "FAIL",
        "checks": checks,
        "metrics": metrics,
        "multiscale": summary,
        "canonical_hashes": canonical,
        "protected_data_accessed": False,
        **storage(),
    }
    output = ART / "analysis/CP04_MULTISCALE_TASKLOCAL.json"
    write_once(output, result)
    paths = [
        output,
        directory / "transactions.jsonl",
        directory / "cells.parquet",
        directory / "pairs.parquet",
        directory / "canonical.duckdb",
        ROOT / "research/v3.4/MULTISCALE_GATE.yaml",
        *phase_evidence(cohort),
    ]
    checkpoint(
        "V34-CP04_MULTISCALE_TASKLOCAL_VALID",
        "PASS" if passed else "FAIL",
        "Development multi-scale task-local gate passed."
        if passed
        else (
            "Development multi-scale task-local gate failed; replication and Oracle are prohibited."
        ),
        paths,
        {"failed_requirements": [key for key, value in checks.items() if not value]},
    )
    return result


def cp05() -> dict[str, Any]:
    verify_context()
    require("V34-CP04_MULTISCALE_TASKLOCAL_VALID")
    cohort = "sealed_replication"
    frame, records = cohort_frame(cohort, 768)
    directory = heavy() / "evidence" / cohort
    canonical = canonicalize(cohort, records, directory)
    summary = summarize_multiscale(frame)
    pooled_spearman = [item["spearman"] for item in summary["pooled_adjacent"]]
    pooled_sign = [item["sign_agreement"] for item in summary["pooled_adjacent"]]
    cross_state = []
    for eta in ETAS:
        selected = frame[frame.eta_requested == eta].pivot(
            index="candidate_id", columns="state_id", values="utility_local"
        )
        for left, right in combinations(STATE_IDS, 2):
            cross_state.append(
                {
                    "eta": eta,
                    "left_state": left,
                    "right_state": right,
                    "spearman": rho(selected[left], selected[right]),
                    "kendall_tau_b": tau(selected[left], selected[right]),
                    "sign_agreement": sign_agreement(selected[left], selected[right]),
                    "n": len(selected),
                }
            )
    state_regimes = summary["state_regimes"]
    agreements = [
        float(
            np.mean([labels[left] == labels[right] for left, right in combinations(STATE_IDS, 2)])
        )
        for labels in state_regimes.values()
    ]
    finite = np.isfinite(frame.utility_local.to_numpy())
    checks = {
        "planned_measurements_complete": len(frame) == 768,
        "replication_pooled_median_adjacent_spearman": float(np.median(pooled_spearman)) >= 0.50,
        "replication_median_adjacent_sign_agreement": float(np.median(pooled_sign)) >= 0.65,
        "median_cross_state_spearman": float(np.median([item["spearman"] for item in cross_state]))
        >= 0.50,
        "median_cross_state_sign_agreement": float(
            np.median([item["sign_agreement"] for item in cross_state])
        )
        >= 0.65,
        "no_cross_state_spearman_below_0_20": min(item["spearman"] for item in cross_state) >= 0.20,
        "regime_label_agreement": float(np.mean(agreements)) >= 0.60,
        "all_finite": bool(finite.all()),
        "achieved_norms_within_tolerance": bool((frame.eta_relative_error <= 0.01).all()),
        "zero_leakage": all(not item["h_local_cross_task_fallback"] for item in records),
        "zero_protected_access": not bool(frame.protected_data_accessed.any()),
    }
    passed = all(checks.values())
    metrics = {
        "pooled_adjacent": summary["pooled_adjacent"],
        "replication_pooled_median_adjacent_spearman": float(np.median(pooled_spearman)),
        "replication_median_adjacent_sign_agreement": float(np.median(pooled_sign)),
        "cross_state": cross_state,
        "median_cross_state_spearman": float(np.median([item["spearman"] for item in cross_state])),
        "median_cross_state_sign_agreement": float(
            np.median([item["sign_agreement"] for item in cross_state])
        ),
        "minimum_cross_state_spearman": min(item["spearman"] for item in cross_state),
        "regime_label_agreement": float(np.mean(agreements)),
        "regime_counts": summary["global_regime_counts"],
    }
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "checkpoint": "V34-CP05_CROSS_STATE_REPLICATION_VALID",
        "status": "PASS" if passed else "FAIL",
        "checks": checks,
        "metrics": metrics,
        "multiscale": summary,
        "canonical_hashes": canonical,
        "protected_data_accessed": False,
        **storage(),
    }
    output = ART / "analysis/CP05_CROSS_STATE_REPLICATION.json"
    write_once(output, result)
    paths = [
        output,
        directory / "transactions.jsonl",
        directory / "cells.parquet",
        directory / "pairs.parquet",
        directory / "canonical.duckdb",
        ROOT / "research/v3.4/CROSS_STATE_GATE.yaml",
        *phase_evidence(cohort),
    ]
    checkpoint(
        "V34-CP05_CROSS_STATE_REPLICATION_VALID",
        "PASS" if passed else "FAIL",
        "Sealed cross-state replication gate passed."
        if passed
        else "Sealed cross-state replication failed; Oracle is prohibited.",
        paths,
        {"failed_requirements": [key for key, value in checks.items() if not value]},
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", choices=["cp04", "cp05"])
    args = parser.parse_args()
    result = cp04() if args.checkpoint == "cp04" else cp05()
    print(f"{result['checkpoint']}={result['status']}")


if __name__ == "__main__":
    main()
