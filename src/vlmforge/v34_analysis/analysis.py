# ruff: noqa: E501
# mypy: ignore-errors
# mypy: disable-error-code=import-untyped
from __future__ import annotations

import json
import math
import warnings
from itertools import combinations
from pathlib import Path
from typing import Any

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats
from statsmodels.formula.api import mixedlm

from vlmforge.v34.analysis import regime
from vlmforge.v34.utility import load_data, read_records, validate_prefix
from vlmforge.v34_analysis.constants import (
    ART,
    DELTA_CURVE,
    ETAS,
    FIGURES,
    GLOBAL_BOOTSTRAP_SEED,
    HEAVY,
    HISTORICAL_TAGS,
    MASTER,
    MATERIAL,
    PSEUDO_REPLICATION_SEED,
    REPORT,
    ROOT,
    SOURCE_COMMIT,
    SOURCE_PROTOCOL_ID,
    SOURCE_TAG,
    STATE_PAIRS,
    STATES,
    SUPPLEMENT_PROTOCOL_ID,
    TABLES,
    V34_HEAVY,
)
from vlmforge.v34_analysis.io import (
    atomic_json,
    canonical_sha256,
    checkpoint,
    git,
    now,
    require_branch,
    sha256_file,
    write_table,
)
from vlmforge.v34_analysis.metrics import (
    adjust_pvalues,
    best_eta,
    curve_shape,
    icc,
    kendall_w,
    material_label,
    pair_metrics,
    practical_eta_set,
    rollout_metrics,
    safe_kendall,
    safe_spearman,
    standardized_mean_difference,
)

matplotlib.use("Agg")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _source_replay() -> dict[str, Any]:
    require_branch()
    if git("rev-parse", f"{SOURCE_TAG}^{{}}") != SOURCE_COMMIT:
        raise RuntimeError("Pinned V3.4 tag mismatch")
    for tag, commit in HISTORICAL_TAGS.items():
        if git("rev-parse", f"{tag}^{{}}") != commit:
            raise RuntimeError(f"Historical tag mismatch: {tag}")
    if git(
        "diff",
        SOURCE_TAG,
        "--",
        "artifacts/v3.4",
        "reports/v3.4",
        "research/v3.4",
        "src/vlmforge/v34",
        "tests/v3_4",
    ):
        raise RuntimeError("Historical V3.4 tracked bytes changed")

    terminal = _read_json(ROOT / "artifacts/v3.4/TERMINAL_STATE.json")
    cp04 = _read_json(ROOT / "artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json")
    cp05 = _read_json(ROOT / "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json")
    if terminal["terminal_state"] != "COMPLETE_ITERATE_NEW_PROTOCOL":
        raise RuntimeError("Unexpected V3.4 terminal state")
    if cp04["status"] != "PASS" or cp05["status"] != "FAIL":
        raise RuntimeError("Unexpected frozen CP04/CP05 state")

    latest: dict[str, Path] = {}
    for path in (ROOT / "artifacts/v3.4/checkpoints").glob("*/checkpoint.json"):
        key = path.parent.name.rsplit("_attempt_", 1)[0]
        if key not in latest or path.parent.name > latest[key].parent.name:
            latest[key] = path
    bound = 0
    for path in latest.values():
        record = _read_json(path)
        manifest = _read_json(path.parent / "artifact_manifest.json")
        for name, digest in manifest.items():
            if sha256_file(path.parent / name) != digest:
                raise RuntimeError(f"Checkpoint manifest mismatch: {path.parent / name}")
        for name, digest in record["artifact_hashes"].items():
            if sha256_file(Path(name)) != digest:
                raise RuntimeError(f"Checkpoint evidence mismatch: {name}")
            bound += 1

    freeze = _read_json(ROOT / "artifacts/v3.4/frozen/PREMEASUREMENT_FREEZE.json")
    for name, digest in freeze["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise RuntimeError(f"Frozen artifact mismatch: {name}")

    counts: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for cohort, expected in (("development", 2304), ("sealed_replication", 768)):
        _, mappings = load_data(cohort)
        raw = V34_HEAVY / "evidence" / cohort / "transactions.jsonl"
        records = read_records(raw)
        validate_prefix(records, mappings, cohort)
        keys = {(r["candidate_id"], r["state_id"], float(r["eta_requested"])) for r in records}
        if len(records) != expected or len(keys) != expected:
            raise RuntimeError(f"{cohort} transaction count/key mismatch")
        for record in records:
            pair_mean = np.mean([float(p["improvement"]) for p in record["pair_losses"]])
            if (
                len(record["pair_losses"]) != 8
                or abs(pair_mean - float(record["utility_local"])) > 1e-12
                or record["protected_data_accessed"]
                or record["h_local_cross_task_fallback"]
                or not record["restoration_exact"]
            ):
                raise RuntimeError(f"Scientific record mismatch: {record['record_hash']}")
        counts[f"{cohort}_cells"] = len(records)
        counts[f"{cohort}_pairs"] = 8 * len(records)
        hashes[str(raw)] = sha256_file(raw)

    release = Path(terminal["local_release"]["path"])
    sums = release / "SHA256SUMS.txt"
    release_ok = sums.exists() and terminal["local_release"]["checksum_replay"] == "PASS"
    return {
        "status": "PASS",
        "source_tag": SOURCE_TAG,
        "source_commit": SOURCE_COMMIT,
        "historical_tags": HISTORICAL_TAGS,
        "latest_checkpoint_bound_artifacts": bound,
        "freeze_paths_verified": len(freeze["hashes"]),
        "counts": counts,
        "raw_hashes": hashes,
        "cp04_status": cp04["status"],
        "cp05_status": cp05["status"],
        "terminal_state": terminal["terminal_state"],
        "historical_invalid_cp01_attempt_retained": True,
        "local_release_checksum_status": "PASS" if release_ok else "FAIL",
        "protected_or_public_access": False,
        "new_scientific_gpu_work": False,
    }


def _freeze() -> dict[str, Any]:
    definitions = {
        "supplement_protocol_id": SUPPLEMENT_PROTOCOL_ID,
        "source_tag": SOURCE_TAG,
        "source_commit": SOURCE_COMMIT,
        "master_sha256": sha256_file(MASTER),
        "evidence_classes": ["POSTHOC_DERIVED", "POSTHOC_SENSITIVITY", "POSTHOC_EXPLORATORY_MODEL"],
        "etas": list(ETAS),
        "states": list(STATES),
        "material_threshold": MATERIAL,
        "curve_delta": DELTA_CURVE,
        "rollout_classes": {
            "EXACT_SAME_ROLLOUT": "identical token IDs",
            "HIGHLY_SIMILAR": "edit similarity >=0.80",
            "DIFFERENT": "otherwise",
        },
        "sensitivity_quartiles": "development-only cutpoints applied unchanged to replication",
        "bootstrap": {
            "global_iterations": 10000,
            "pseudo_replication_iterations": 10000,
            "major_slice_iterations": 5000,
            "unit": "candidate block",
        },
        "seeds": {
            "global": GLOBAL_BOOTSTRAP_SEED,
            "pseudo_replication": PSEUDO_REPLICATION_SEED,
            "slice": 34034003,
        },
        "models": {
            "families": ["ridge_or_logistic", "gradient_boosting", "random_forest"],
            "maximum_configs_per_target": 12,
            "fit": "development_only",
            "replication_evaluation": "once",
        },
        "multiple_testing": {"CORE": "Holm", "EXPLORATORY": "BH-FDR"},
        "prohibitions": [
            "new scientific GPU work",
            "model forward or generation",
            "teacher scoring",
            "KD or OPD",
            "Oracle or UC-OPD",
            "new utility acquisition",
            "protected/public evaluation",
            "V3.5 execution",
            "historical mutation",
        ],
        "frozen_at": now(),
    }
    target = ROOT / "research/v3.4-analysis-supplement/FROZEN_ANALYSIS_DEFINITIONS.json"
    atomic_json(target, definitions)
    return definitions


def _canonical() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cell_frames: list[pd.DataFrame] = []
    pair_frames: list[pd.DataFrame] = []
    for cohort in ("development", "sealed_replication"):
        records = read_records(V34_HEAVY / "evidence" / cohort / "transactions.jsonl")
        cells = pd.DataFrame([{k: v for k, v in r.items() if k != "pair_losses"} for r in records])
        pairs = pd.DataFrame(
            [
                {
                    "protocol_id": r["protocol_id"],
                    "cohort": cohort,
                    "candidate_id": r["candidate_id"],
                    "task_family": r["task_family"],
                    "difficulty": r["difficulty"],
                    "state_id": r["state_id"],
                    "eta_requested": r["eta_requested"],
                    **p,
                }
                for r in records
                for p in r["pair_losses"]
            ]
        )
        cell_frames.append(cells)
        pair_frames.append(pairs)
    cell = pd.concat(cell_frames, ignore_index=True)
    pair = pd.concat(pair_frames, ignore_index=True)
    cell["material_label"] = cell.utility_local.map(lambda x: material_label(float(x)))
    candidate = cell.groupby(
        ["cohort", "candidate_id", "task_family", "difficulty"], as_index=False
    ).agg(
        mean_utility=("utility_local", "mean"),
        utility_sd=("utility_local", "std"),
        mean_student_entropy=("student_entropy", "mean"),
        mean_teacher_entropy=("teacher_entropy", "mean"),
        mean_student_margin=("student_margin", "mean"),
        mean_teacher_margin=("teacher_margin", "mean"),
        mean_jsd=("student_teacher_jsd", "mean"),
        mean_kd_loss=("kd_loss", "mean"),
        mean_gradient_norm=("gradient_norm", "mean"),
        mean_completion_length=("completion_length", "mean"),
    )
    if len(cell) != 3072 or len(pair) != 24576 or len(candidate) != 256:
        raise RuntimeError("Canonical reconstruction count mismatch")
    aggregated = pair.groupby(
        ["cohort", "candidate_id", "state_id", "eta_requested"]
    ).improvement.mean()
    joined = cell.set_index(["cohort", "candidate_id", "state_id", "eta_requested"]).utility_local
    if float((aggregated - joined).abs().max()) > 1e-12:
        raise RuntimeError("Pair aggregation mismatch")
    canonical = HEAVY / "canonical"
    canonical.mkdir(parents=True, exist_ok=True)
    for frame, name in (
        (cell, "CELL_CANONICAL"),
        (pair, "PAIR_CANONICAL"),
        (candidate, "CANDIDATE_CANONICAL"),
    ):
        frame.to_parquet(canonical / f"{name}.parquet", index=False)
        frame.to_csv(canonical / f"{name}.csv", index=False)
        # Compact repository tables intentionally omit list-valued and raw-path fields.
        compact = frame[
            [
                c
                for c in frame.columns
                if c not in {"completion_token_ids", "h_local_ids", "logits_path"}
            ]
        ]
        write_table(compact, name)
    con = duckdb.connect(str(canonical / "canonical.duckdb"))
    con.register("cell_df", cell)
    con.register("pair_df", pair)
    con.register("candidate_df", candidate)
    con.execute("CREATE OR REPLACE TABLE CELL_CANONICAL AS SELECT * FROM cell_df")
    con.execute("CREATE OR REPLACE TABLE PAIR_CANONICAL AS SELECT * FROM pair_df")
    con.execute("CREATE OR REPLACE TABLE CANDIDATE_CANONICAL AS SELECT * FROM candidate_df")
    con.close()
    return cell, pair, candidate


def _cp_reconstruction(cell: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    archived04 = _read_json(ROOT / "artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json")
    archived05 = _read_json(ROOT / "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json")
    dev = cell[cell.cohort == "development"]
    rep = cell[cell.cohort == "sealed_replication"]
    adjacent_rows: list[dict[str, Any]] = []
    for cohort, frame in (("development", dev), ("sealed_replication", rep)):
        for state in STATES:
            pivot = frame[frame.state_id == state].pivot(
                index="candidate_id", columns="eta_requested", values="utility_local"
            )
            for left, right in zip(ETAS[:-1], ETAS[1:], strict=True):
                rho, _ = safe_spearman(pivot[left], pivot[right])
                adjacent_rows.append(
                    {
                        "cohort": cohort,
                        "state_id": state,
                        "left_eta": left,
                        "right_eta": right,
                        "spearman": rho,
                        "sign_agreement": float(
                            np.mean(np.sign(pivot[left]) == np.sign(pivot[right]))
                        ),
                    }
                )
    adjacent = pd.DataFrame(adjacent_rows)
    cp04_metrics = archived04["metrics"]
    rebuilt04 = {
        "valid_measurement_fraction": float(np.isfinite(dev.utility_local).mean()),
        "complete_twelve_cell_candidate_fraction": float(
            (dev.groupby("candidate_id").size() == 12).mean()
        ),
        "median_nine_state_adjacent_spearman": float(
            adjacent[adjacent.cohort == "development"].spearman.median()
        ),
        "median_nine_adjacent_sign_agreement": float(
            adjacent[adjacent.cohort == "development"].sign_agreement.median()
        ),
    }
    for key, value in rebuilt04.items():
        if not np.isclose(float(cp04_metrics[key]), value, rtol=0, atol=1e-12):
            raise RuntimeError(f"CP04 reconstruction mismatch: {key}")

    cross_rows = _state_pair_eta(rep, cohorts=("sealed_replication",))
    rebuilt05 = {
        "median_cross_state_spearman": float(cross_rows.spearman.median()),
        "minimum_cross_state_spearman": float(cross_rows.spearman.min()),
        "median_cross_state_sign_agreement": float(cross_rows.raw_sign_agreement.median()),
    }
    for key, value in rebuilt05.items():
        if not np.isclose(float(archived05["metrics"][key]), value, rtol=0, atol=1e-12):
            raise RuntimeError(f"CP05 reconstruction mismatch: {key}")
    cp04_table = pd.DataFrame(
        [{"archived_status": "PASS", **rebuilt04, "evidence_class": "POSTHOC_DERIVED"}]
    )
    cp05_table = pd.DataFrame(
        [
            {
                "archived_status": "FAIL",
                **rebuilt05,
                "regime_label_agreement": archived05["metrics"]["regime_label_agreement"],
                "failed_requirements": ";".join(
                    k for k, v in archived05["checks"].items() if not v
                ),
                "evidence_class": "POSTHOC_DERIVED",
            }
        ]
    )
    global_table = pd.DataFrame(
        [
            {
                "cells": len(cell),
                "pairs": len(cell) * 8,
                "candidates": cell.candidate_id.nunique(),
                "development_cells": len(dev),
                "replication_cells": len(rep),
                "cp04": "PASS",
                "cp05": "FAIL",
                "terminal_state": "COMPLETE_ITERATE_NEW_PROTOCOL",
                "evidence_class": "POSTHOC_DERIVED",
            }
        ]
    )
    return global_table, cp04_table, cp05_table


def _state_pair_eta(
    cell: pd.DataFrame, cohorts: tuple[str, ...] = ("development", "sealed_replication")
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cohort in cohorts:
        frame = cell[cell.cohort == cohort]
        for eta in ETAS:
            pivot = frame[frame.eta_requested == eta].pivot(
                index="candidate_id", columns="state_id", values="utility_local"
            )
            for left, right in STATE_PAIRS:
                rows.append(
                    {
                        "cohort": cohort,
                        "eta": eta,
                        "left_state": left,
                        "right_state": right,
                        **pair_metrics(pivot[left], pivot[right]),
                        "evidence_class": "POSTHOC_DERIVED",
                    }
                )
    return pd.DataFrame(rows)


def _joint_and_icc(cell: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(GLOBAL_BOOTSTRAP_SEED)
    joint_rows: list[dict[str, Any]] = []
    icc_rows: list[dict[str, Any]] = []
    bland_rows: list[dict[str, Any]] = []
    for cohort, frame in cell.groupby("cohort", sort=True):
        for eta in ETAS:
            pivot = frame[frame.eta_requested == eta].pivot(
                index="candidate_id", columns="state_id", values="utility_local"
            )[list(STATES)]
            pair_rhos, pair_taus = [], []
            for left, right in STATE_PAIRS:
                pm = pair_metrics(pivot[left], pivot[right])
                pair_rhos.append(pm["spearman"])
                pair_taus.append(pm["kendall_tau_b"])
                bland_rows.append(
                    {
                        "cohort": cohort,
                        "eta": eta,
                        "left_state": left,
                        "right_state": right,
                        "n": len(pivot),
                        "mean_difference": pm["mean_difference"],
                        "sd_difference": pm["sd_difference"],
                        "loa_low": pm["loa_low"],
                        "loa_high": pm["loa_high"],
                        "evidence_class": "POSTHOC_DERIVED",
                    }
                )
            joint_rows.append(
                {
                    "cohort": cohort,
                    "eta": eta,
                    "n": len(pivot),
                    "kendall_w": kendall_w(pivot.to_numpy()),
                    "mean_pairwise_spearman": np.mean(pair_rhos),
                    "median_pairwise_spearman": np.median(pair_rhos),
                    "min_pairwise_spearman": np.min(pair_rhos),
                    "mean_pairwise_kendall": np.mean(pair_taus),
                    "evidence_class": "POSTHOC_DERIVED",
                }
            )
            boots_a, boots_c = [], []
            values = pivot.to_numpy()
            for _ in range(10000):
                sample = values[rng.integers(0, len(values), len(values))]
                a, c = icc(sample, True), icc(sample, False)
                if a is not None:
                    boots_a.append(a)
                if c is not None:
                    boots_c.append(c)
            icc_rows.append(
                {
                    "cohort": cohort,
                    "eta": eta,
                    "n_candidates": len(pivot),
                    "n_states": 3,
                    "icc_a1": icc(values, True),
                    "icc_a1_ci_low": np.quantile(boots_a, 0.025),
                    "icc_a1_ci_high": np.quantile(boots_a, 0.975),
                    "icc_c1": icc(values, False),
                    "icc_c1_ci_low": np.quantile(boots_c, 0.025),
                    "icc_c1_ci_high": np.quantile(boots_c, 0.975),
                    "limitation": "Only three bridge states",
                    "evidence_class": "POSTHOC_DERIVED",
                }
            )
    return pd.DataFrame(joint_rows), pd.DataFrame(icc_rows), pd.DataFrame(bland_rows)


def _replication_summary(
    cell: pd.DataFrame, pair_eta: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    archived = _read_json(ROOT / "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json")
    actual_regime = float(archived["metrics"]["regime_label_agreement"])
    rows: list[dict[str, Any]] = []
    for metric in (
        "spearman",
        "kendall_tau_b",
        "raw_sign_agreement",
        "material_agreement",
        "ccc",
        "mae",
        "rmse",
    ):
        dev = pair_eta[pair_eta.cohort == "development"][metric].astype(float)
        rep = pair_eta[pair_eta.cohort == "sealed_replication"][metric].astype(float)
        rows.append(
            {
                "metric": metric,
                "development_median": dev.median(),
                "replication_median": rep.median(),
                "replication_minus_development": rep.median() - dev.median(),
                "evidence_class": "POSTHOC_DERIVED",
            }
        )

    dev_cell = cell[cell.cohort == "development"]
    candidate_order = sorted(dev_cell.candidate_id.unique())
    candidate_index = {candidate: i for i, candidate in enumerate(candidate_order)}
    task_by_candidate = (
        dev_cell.drop_duplicates("candidate_id").set_index("candidate_id").task_family
    )
    tasks = sorted(task_by_candidate.unique())
    task_indices = {
        task: np.asarray(
            [candidate_index[c] for c in candidate_order if task_by_candidate[c] == task]
        )
        for task in tasks
    }
    wide = dev_cell.pivot(
        index="candidate_id", columns=["eta_requested", "state_id"], values="utility_local"
    ).loc[candidate_order]
    utility = np.stack(
        [wide[(eta, state)].to_numpy() for eta in ETAS for state in STATES], axis=1
    ).reshape(len(candidate_order), len(ETAS), len(STATES))
    regime_names = [
        "ROBUST_HELPFUL",
        "ROBUST_HARMFUL",
        "SCALE_OR_STATE_SENSITIVE",
        "UNCERTAIN_MIXED",
    ]
    regime_codes = np.empty((len(candidate_order), len(STATES)), dtype=np.int8)
    for candidate_i in range(len(candidate_order)):
        for state_i in range(len(STATES)):
            regime_codes[candidate_i, state_i] = regime_names.index(
                regime(utility[candidate_i, :, state_i].tolist(), 4)
            )
    rng = np.random.default_rng(PSEUDO_REPLICATION_SEED)
    distributions: dict[str, list[float]] = {
        "median_spearman": [],
        "minimum_spearman": [],
        "median_sign_agreement": [],
        "regime_agreement": [],
        "median_kendall_w": [],
    }
    for eta in ETAS:
        for left, right in STATE_PAIRS:
            distributions[f"spearman_eta={eta}|{left}-{right}"] = []

    def fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])

    for _ in range(10000):
        chosen = np.concatenate(
            [rng.choice(task_indices[task], size=8, replace=False) for task in tasks]
        )
        sample = utility[chosen]
        rhos: list[float] = []
        signs: list[float] = []
        ws: list[float] = []
        for eta_i, eta in enumerate(ETAS):
            ws.append(float(kendall_w(sample[:, eta_i, :]) or 0.0))
            for left, right in STATE_PAIRS:
                left_i, right_i = STATES.index(left), STATES.index(right)
                rho = fast_spearman(sample[:, eta_i, left_i], sample[:, eta_i, right_i])
                rhos.append(rho)
                signs.append(
                    float(
                        np.mean(
                            np.sign(sample[:, eta_i, left_i]) == np.sign(sample[:, eta_i, right_i])
                        )
                    )
                )
                distributions[f"spearman_eta={eta}|{left}-{right}"].append(rho)
        distributions["median_spearman"].append(float(np.median(rhos)))
        distributions["minimum_spearman"].append(float(np.min(rhos)))
        distributions["median_sign_agreement"].append(float(np.median(signs)))
        selected_regimes = regime_codes[chosen]
        distributions["regime_agreement"].append(
            float(
                np.mean(
                    [
                        selected_regimes[:, left] == selected_regimes[:, right]
                        for left, right in ((0, 1), (0, 2), (1, 2))
                    ]
                )
            )
        )
        distributions["median_kendall_w"].append(float(np.median(ws)))
    actual = {
        "median_spearman": float(
            pair_eta[pair_eta.cohort == "sealed_replication"].spearman.median()
        ),
        "minimum_spearman": float(pair_eta[pair_eta.cohort == "sealed_replication"].spearman.min()),
        "median_sign_agreement": float(
            pair_eta[pair_eta.cohort == "sealed_replication"].raw_sign_agreement.median()
        ),
        "regime_agreement": actual_regime,
        "median_kendall_w": float(
            np.median(
                [
                    kendall_w(
                        cell[(cell.cohort == "sealed_replication") & (cell.eta_requested == eta)]
                        .pivot(index="candidate_id", columns="state_id", values="utility_local")[
                            list(STATES)
                        ]
                        .to_numpy()
                    )
                    for eta in ETAS
                ]
            )
        ),
    }
    for _, row in pair_eta[pair_eta.cohort == "sealed_replication"].iterrows():
        actual[f"spearman_eta={row.eta}|{row.left_state}-{row.right_state}"] = float(row.spearman)
    summary = []
    raw_rows = []
    for name, values in distributions.items():
        arr = np.asarray(values)
        observed = actual[name]
        percentile = float(np.mean(arr <= observed))
        lower = float((np.sum(arr <= observed) + 1) / (len(arr) + 1))
        upper = float((np.sum(arr >= observed) + 1) / (len(arr) + 1))
        summary.append(
            {
                "statistic": name,
                "actual_replication": observed,
                "pseudo_mean": arr.mean(),
                "pseudo_sd": arr.std(ddof=1),
                "pseudo_q025": np.quantile(arr, 0.025),
                "pseudo_q975": np.quantile(arr, 0.975),
                "actual_percentile": percentile,
                "one_sided_lower_tail_p": lower,
                "two_sided_extremeness": min(1.0, 2 * min(lower, upper)),
                "iterations": 10000,
                "interpretation": "post-hoc, not confirmatory",
                "evidence_class": "POSTHOC_SENSITIVITY",
            }
        )
        raw_rows.extend(
            {"iteration": i, "statistic": name, "value": value} for i, value in enumerate(values)
        )
    write_table(pd.DataFrame(raw_rows), "PSEUDO_REPLICATION_DRAWS", heavy=True)
    return pd.DataFrame(rows), pd.DataFrame(summary)


def _task_slices(cell: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(34034003)
    for cohort, cohort_frame in cell.groupby("cohort", sort=True):
        for slice_type, group_cols in (
            ("task", ["task_family"]),
            ("difficulty", ["difficulty"]),
            ("task_x_difficulty", ["task_family", "difficulty"]),
        ):
            for keys, frame in cohort_frame.groupby(group_cols, sort=True):
                key_tuple = keys if isinstance(keys, tuple) else (keys,)
                label = "|".join(map(str, key_tuple))
                for eta in ETAS:
                    pivot = frame[frame.eta_requested == eta].pivot(
                        index="candidate_id", columns="state_id", values="utility_local"
                    )
                    for left, right in STATE_PAIRS:
                        if len(pivot) < 2:
                            metrics = {"n": len(pivot)}
                        else:
                            metrics = pair_metrics(pivot[left], pivot[right])
                        n = int(metrics["n"])
                        bootstrap_low = bootstrap_high = None
                        if n >= 20:
                            indices = rng.integers(0, n, size=(5000, n))
                            x = pivot[left].to_numpy()[indices]
                            y = pivot[right].to_numpy()[indices]
                            rx = stats.rankdata(x, axis=1)
                            ry = stats.rankdata(y, axis=1)
                            rx -= rx.mean(axis=1, keepdims=True)
                            ry -= ry.mean(axis=1, keepdims=True)
                            denominator = np.sqrt((rx**2).sum(axis=1) * (ry**2).sum(axis=1))
                            bootstrap = np.divide(
                                (rx * ry).sum(axis=1),
                                denominator,
                                out=np.full(5000, np.nan),
                                where=denominator > 0,
                            )
                            finite = bootstrap[np.isfinite(bootstrap)]
                            if len(finite):
                                bootstrap_low = float(np.quantile(finite, 0.025))
                                bootstrap_high = float(np.quantile(finite, 0.975))
                        rows.append(
                            {
                                "cohort": cohort,
                                "slice_type": slice_type,
                                "slice": label,
                                "eta": eta,
                                "left_state": left,
                                "right_state": right,
                                "interpretation_level": "FULL"
                                if n >= 20
                                else "LOW_N"
                                if n >= 10
                                else "DISTRIBUTION_ONLY",
                                "spearman_bootstrap_low": bootstrap_low,
                                "spearman_bootstrap_high": bootstrap_high,
                                "bootstrap_iterations": 5000 if n >= 20 else 0,
                                **metrics,
                                "evidence_class": "POSTHOC_DERIVED",
                            }
                        )
    result = pd.DataFrame(rows)
    valid = result.spearman_raw_p.notna()
    result.loc[valid, "spearman_bh_fdr"] = adjust_pvalues(
        result.loc[valid, "spearman_raw_p"].tolist(), "fdr_bh"
    )
    return result


def _sensitivity(cell: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ranked = cell.copy()
    ranked["candidate_rank"] = ranked.groupby(
        ["cohort", "state_id", "eta_requested"]
    ).utility_local.rank(ascending=False, method="average")
    for (cohort, candidate_id), frame in ranked.groupby(["cohort", "candidate_id"], sort=True):
        pivot = frame.pivot(index="eta_requested", columns="state_id", values="utility_local").loc[
            list(ETAS), list(STATES)
        ]
        ranges = pivot.max(axis=1) - pivot.min(axis=1)
        signs = np.sign(pivot.to_numpy())
        mats = pivot.map(lambda x: material_label(float(x))).to_numpy()
        pair_curve_rmse = [
            float(np.sqrt(np.mean((pivot[a] - pivot[b]) ** 2))) for a, b in STATE_PAIRS
        ]
        rank_pivot = frame.pivot(
            index="eta_requested", columns="state_id", values="candidate_rank"
        ).loc[list(ETAS), list(STATES)]
        rank_dispersion = float(
            rank_pivot.std(axis=1, ddof=1).mean() / (192 if cohort == "development" else 64)
        )
        rows.append(
            {
                "cohort": cohort,
                "candidate_id": candidate_id,
                "task_family": frame.task_family.iloc[0],
                "difficulty": frame.difficulty.iloc[0],
                "ssi_mean_sd": float(pivot.std(axis=1, ddof=1).mean()),
                "ssi_mean_range": float(ranges.mean()),
                "ssi_max_range": float(ranges.max()),
                "sign_disagreement_rate": float(np.mean([len(set(row)) > 1 for row in signs])),
                "material_disagreement_rate": float(np.mean([len(set(row)) > 1 for row in mats])),
                "rank_dispersion": rank_dispersion,
                "mean_pairwise_curve_rmse": float(np.mean(pair_curve_rmse)),
                "evidence_class": "POSTHOC_DERIVED",
            }
        )
    result = pd.DataFrame(rows)
    cuts = (
        result[result.cohort == "development"].ssi_mean_range.quantile([0.25, 0.5, 0.75]).to_numpy()
    )
    result["sensitivity_quartile"] = np.searchsorted(cuts, result.ssi_mean_range, side="right") + 1
    result["development_cutpoints"] = ",".join(f"{x:.12g}" for x in cuts)
    return result


def _anova(frame: pd.DataFrame, label: str) -> dict[str, Any]:
    pivot = frame.pivot(
        index="candidate_id", columns=["state_id", "eta_requested"], values="utility_local"
    )
    x = pivot.to_numpy().reshape(len(pivot), len(STATES), len(ETAS))
    grand = x.mean()
    cmean = x.mean(axis=(1, 2))
    smean = x.mean(axis=(0, 2))
    emean = x.mean(axis=(0, 1))
    cs = x.mean(axis=2) - cmean[:, None] - smean[None, :] + grand
    ce = x.mean(axis=1) - cmean[:, None] - emean[None, :] + grand
    se = x.mean(axis=0) - smean[:, None] - emean[None, :] + grand
    residual = (
        x
        - cmean[:, None, None]
        - smean[None, :, None]
        - emean[None, None, :]
        - cs[:, :, None]
        - ce[:, None, :]
        - se[None, :, :]
        + 2 * grand
    )
    n, s, e = x.shape
    terms = {
        "candidate": (s * e * np.sum((cmean - grand) ** 2), n - 1),
        "state": (n * e * np.sum((smean - grand) ** 2), s - 1),
        "eta": (n * s * np.sum((emean - grand) ** 2), e - 1),
        "candidate_x_state": (e * np.sum(cs**2), (n - 1) * (s - 1)),
        "candidate_x_eta": (s * np.sum(ce**2), (n - 1) * (e - 1)),
        "state_x_eta": (n * np.sum(se**2), (s - 1) * (e - 1)),
        "candidate_x_state_x_eta": (np.sum(residual**2), (n - 1) * (s - 1) * (e - 1)),
    }
    total = float(np.sum((x - grand) ** 2))
    return [
        {
            "scope": label,
            "term": term,
            "sum_squares": float(ss),
            "df": int(df),
            "mean_square": float(ss / df),
            "variance_fraction": float(ss / total),
            "n_candidates": n,
            "evidence_class": "POSTHOC_DERIVED",
        }
        for term, (ss, df) in terms.items()
    ]


def _variance(cell: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    rows.extend(_anova(cell, "overall"))
    for cohort, frame in cell.groupby("cohort", sort=True):
        rows.extend(_anova(frame, str(cohort)))
        for task, task_frame in frame.groupby("task_family", sort=True):
            rows.extend(_anova(task_frame, f"{cohort}|{task}"))
    mixed_rows: list[dict[str, Any]] = []
    for scope, frame in (("overall", cell), *[(str(k), v) for k, v in cell.groupby("cohort")]):
        model_frame = frame.copy()
        model_frame["candidate_group"] = model_frame.cohort + "|" + model_frame.candidate_id
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = mixedlm(
                    "utility_local ~ C(state_id) + C(eta_requested)",
                    model_frame,
                    groups=model_frame["candidate_group"],
                    re_formula="1",
                    vc_formula={
                        "candidate_state": "0 + C(state_id)",
                        "candidate_eta": "0 + C(eta_requested)",
                    },
                )
                fit = model.fit(reml=True, method="lbfgs", maxiter=500, disp=False)
            warning_text = "; ".join(str(w.message) for w in caught)
            mixed_rows.append(
                {
                    "scope": scope,
                    "status": "CONVERGED" if fit.converged else "NOT_CONVERGED",
                    "converged": bool(fit.converged),
                    "singular_or_boundary": bool(
                        np.any(np.asarray(fit.vcomp) < 1e-12)
                        or float(fit.cov_re.iloc[0, 0]) < 1e-12
                        or "boundary" in warning_text.lower()
                    ),
                    "candidate_random_intercept_variance": float(fit.cov_re.iloc[0, 0]),
                    "candidate_state_variance": float(fit.vcomp[0]),
                    "candidate_eta_variance": float(fit.vcomp[1]),
                    "residual_variance": float(fit.scale),
                    "warnings": warning_text,
                    "evidence_class": "POSTHOC_SENSITIVITY",
                }
            )
        except Exception as exc:
            mixed_rows.append(
                {
                    "scope": scope,
                    "status": "GRACEFUL_FAILURE",
                    "converged": False,
                    "singular_or_boundary": None,
                    "warnings": str(exc),
                    "evidence_class": "POSTHOC_SENSITIVITY",
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(mixed_rows)


def _curves_best_headroom(
    cell: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    curves: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    for (cohort, candidate, state), frame in cell.groupby(
        ["cohort", "candidate_id", "state_id"], sort=True
    ):
        ordered = frame.sort_values("eta_requested")
        values = ordered.utility_local.tolist()
        curves.append(
            {
                "cohort": cohort,
                "candidate_id": candidate,
                "state_id": state,
                "task_family": frame.task_family.iloc[0],
                "curve_shape": curve_shape(values),
                "material_sign_path": ">".join(material_label(float(v)) for v in values),
                "evidence_class": "POSTHOC_DERIVED",
            }
        )
        practical = practical_eta_set(ETAS, values)
        best_rows.append(
            {
                "cohort": cohort,
                "candidate_id": candidate,
                "state_id": state,
                "exact_best_eta": best_eta(ETAS, values),
                "practical_optimal_eta_set": ";".join(map(str, practical)),
                "evidence_class": "POSTHOC_DERIVED",
            }
        )
    curve_df, best_df = pd.DataFrame(curves), pd.DataFrame(best_rows)
    for cohort in cell.cohort.unique():
        for left, right in STATE_PAIRS:
            lc = curve_df[(curve_df.cohort == cohort) & (curve_df.state_id == left)].set_index(
                "candidate_id"
            )
            rc = curve_df[(curve_df.cohort == cohort) & (curve_df.state_id == right)].set_index(
                "candidate_id"
            )
            lb = best_df[(best_df.cohort == cohort) & (best_df.state_id == left)].set_index(
                "candidate_id"
            )
            rb = best_df[(best_df.cohort == cohort) & (best_df.state_id == right)].set_index(
                "candidate_id"
            )
            practical_jaccards = []
            for candidate in lb.index:
                a, b = (
                    set(lb.loc[candidate, "practical_optimal_eta_set"].split(";")),
                    set(rb.loc[candidate, "practical_optimal_eta_set"].split(";")),
                )
                practical_jaccards.append(len(a & b) / len(a | b))
            transition_rows.append(
                {
                    "cohort": cohort,
                    "left_state": left,
                    "right_state": right,
                    "n": len(lc),
                    "curve_shape_agreement": float((lc.curve_shape == rc.curve_shape).mean()),
                    "material_sign_path_agreement": float(
                        (lc.material_sign_path == rc.material_sign_path).mean()
                    ),
                    "best_eta_exact_agreement": float(
                        (lb.exact_best_eta == rb.exact_best_eta).mean()
                    ),
                    "best_eta_adjacent_grid_agreement": float(
                        np.mean(np.abs(np.log2(lb.exact_best_eta / rb.exact_best_eta)) <= 1)
                    ),
                    "practical_set_mean_jaccard": float(np.mean(practical_jaccards)),
                    "evidence_class": "POSTHOC_DERIVED",
                }
            )
    transition_df = pd.DataFrame(transition_rows)
    dev = cell[cell.cohort == "development"]
    eta_global = float(dev.groupby("eta_requested").utility_local.mean().idxmax())
    headroom_rows = []
    for cohort, frame in cell.groupby("cohort"):
        pivot = frame.pivot(
            index=["candidate_id", "state_id"], columns="eta_requested", values="utility_local"
        )
        global_values = pivot[eta_global]
        candidate_state_best = pivot.max(axis=1)
        cube = frame.pivot(
            index="candidate_id", columns=["state_id", "eta_requested"], values="utility_local"
        )
        maximin_values = pd.DataFrame(
            {eta: cube.loc[:, [(state, eta) for state in STATES]].min(axis=1) for eta in ETAS}
        )
        maximin_eta = maximin_values.idxmax(axis=1)
        maximin_utility = maximin_values.max(axis=1)
        global_minimum = maximin_values[eta_global]
        headroom_rows.append(
            {
                "cohort": cohort,
                "eta_global_development_selected": eta_global,
                "mean_utility_at_global_eta": float(global_values.mean()),
                "mean_candidate_state_best_utility": float(candidate_state_best.mean()),
                "candidate_state_best_headroom": float(
                    (candidate_state_best - global_values).mean()
                ),
                "mean_state_specific_best_utility": float(
                    frame.groupby(["state_id", "eta_requested"])
                    .utility_local.mean()
                    .groupby(level=0)
                    .max()
                    .mean()
                ),
                "mean_global_eta_regret": float((candidate_state_best - global_values).mean()),
                "most_common_candidate_maximin_eta": float(maximin_eta.mode().iloc[0]),
                "mean_candidate_maximin_utility": float(maximin_utility.mean()),
                "mean_maximin_headroom_vs_global": float((maximin_utility - global_minimum).mean()),
                "claim_boundary": "one-step measured counterfactual headroom only; no long-horizon actionability claim",
                "evidence_class": "POSTHOC_DERIVED",
            }
        )
    return curve_df, best_df, transition_df, pd.DataFrame(headroom_rows)


def _regimes(cell: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort, frame in cell.groupby("cohort"):
        labels: dict[str, dict[str, str]] = {}
        for candidate, cf in frame.groupby("candidate_id"):
            labels[candidate] = {
                state: regime(
                    cf[cf.state_id == state].sort_values("eta_requested").utility_local.tolist(), 4
                )
                for state in STATES
            }
        for left, right in STATE_PAIRS:
            for source in (
                "ROBUST_HELPFUL",
                "ROBUST_HARMFUL",
                "SCALE_OR_STATE_SENSITIVE",
                "UNCERTAIN_MIXED",
            ):
                for target in (
                    "ROBUST_HELPFUL",
                    "ROBUST_HARMFUL",
                    "SCALE_OR_STATE_SENSITIVE",
                    "UNCERTAIN_MIXED",
                ):
                    count = sum(v[left] == source and v[right] == target for v in labels.values())
                    rows.append(
                        {
                            "cohort": cohort,
                            "left_state": left,
                            "right_state": right,
                            "source_regime": source,
                            "target_regime": target,
                            "count": count,
                            "exact_agreement_pair": float(
                                np.mean([v[left] == v[right] for v in labels.values()])
                            ),
                            "polarity_reversals_pair": sum(
                                {v[left], v[right]} == {"ROBUST_HELPFUL", "ROBUST_HARMFUL"}
                                for v in labels.values()
                            ),
                            "evidence_class": "POSTHOC_DERIVED",
                        }
                    )
    return pd.DataFrame(rows)


def _rollout(cell: pd.DataFrame, sensitivity: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    base = cell.sort_values("eta_requested").drop_duplicates(["cohort", "candidate_id", "state_id"])
    sens = sensitivity.set_index(["cohort", "candidate_id"])
    for (cohort, candidate), frame in base.groupby(["cohort", "candidate_id"]):
        by_state = frame.set_index("state_id")
        utilities = cell[(cell.cohort == cohort) & (cell.candidate_id == candidate)].pivot(
            index="eta_requested", columns="state_id", values="utility_local"
        )
        for left, right in STATE_PAIRS:
            rm = rollout_metrics(
                by_state.loc[left, "completion_token_ids"],
                by_state.loc[right, "completion_token_ids"],
            )
            relation = (
                "EXACT_SAME_ROLLOUT"
                if rm["exact_equal"]
                else "HIGHLY_SIMILAR"
                if float(rm["edit_similarity"]) >= 0.80
                else "DIFFERENT"
            )
            pm = pair_metrics(utilities[left], utilities[right])
            rows.append(
                {
                    "cohort": cohort,
                    "candidate_id": candidate,
                    "task_family": frame.task_family.iloc[0],
                    "left_state": left,
                    "right_state": right,
                    "rollout_relation": relation,
                    **rm,
                    "curve_utility_mae": pm["mae"],
                    "curve_utility_ccc": pm["ccc"],
                    "curve_sign_agreement": pm["raw_sign_agreement"],
                    "curve_material_agreement": pm["material_agreement"],
                    "ssi_mean_range": sens.loc[(cohort, candidate), "ssi_mean_range"],
                    "evidence_class": "POSTHOC_DERIVED",
                }
            )
    rollout = pd.DataFrame(rows)
    conditioned = []
    for (cohort, relation), group in rollout.groupby(["cohort", "rollout_relation"]):
        left_values: list[float] = []
        right_values: list[float] = []
        for item in group.itertuples(index=False):
            curves = cell[(cell.cohort == cohort) & (cell.candidate_id == item.candidate_id)].pivot(
                index="eta_requested", columns="state_id", values="utility_local"
            )
            left_values.extend(curves[item.left_state].astype(float).tolist())
            right_values.extend(curves[item.right_state].astype(float).tolist())
        conditional_metrics = pair_metrics(pd.Series(left_values), pd.Series(right_values))
        conditioned.append(
            {
                "cohort": cohort,
                "rollout_relation": relation,
                "n_candidate_state_pairs": len(group),
                "mean_absolute_utility_disagreement": group.curve_utility_mae.mean(),
                "median_ccc": group.curve_utility_ccc.median(),
                "mean_sign_agreement": group.curve_sign_agreement.mean(),
                "mean_material_agreement": group.curve_material_agreement.mean(),
                "mean_ssi": group.ssi_mean_range.mean(),
                "pooled_spearman": conditional_metrics["spearman"],
                "pooled_kendall_tau_b": conditional_metrics["kendall_tau_b"],
                "pooled_ccc": conditional_metrics["ccc"],
                "pooled_sign_agreement": conditional_metrics["raw_sign_agreement"],
                "pooled_material_agreement": conditional_metrics["material_agreement"],
                "evidence_class": "POSTHOC_DERIVED",
            }
        )
    conditioned_frame = pd.DataFrame(conditioned)
    rng = np.random.default_rng(34034004)
    for cohort, cohort_rollout in rollout.groupby("cohort"):
        candidates = cohort_rollout.candidate_id.unique()
        aggregate = []
        for candidate in candidates:
            candidate_rows = cohort_rollout[cohort_rollout.candidate_id == candidate]
            same_rows = candidate_rows[
                candidate_rows.rollout_relation == "EXACT_SAME_ROLLOUT"
            ].curve_utility_mae
            different_rows = candidate_rows[
                candidate_rows.rollout_relation == "DIFFERENT"
            ].curve_utility_mae
            aggregate.append(
                (
                    float(same_rows.sum()),
                    len(same_rows),
                    float(different_rows.sum()),
                    len(different_rows),
                )
            )
        aggregate_array = np.asarray(aggregate)
        differences = []
        for _ in range(10000):
            sampled = aggregate_array[rng.integers(0, len(candidates), len(candidates))].sum(axis=0)
            if sampled[1] and sampled[3]:
                differences.append(float(sampled[0] / sampled[1] - sampled[2] / sampled[3]))
        mask = conditioned_frame.cohort == cohort
        conditioned_frame.loc[mask, "same_minus_different_mae"] = float(
            cohort_rollout[
                cohort_rollout.rollout_relation == "EXACT_SAME_ROLLOUT"
            ].curve_utility_mae.mean()
            - cohort_rollout[
                cohort_rollout.rollout_relation == "DIFFERENT"
            ].curve_utility_mae.mean()
        )
        conditioned_frame.loc[mask, "same_minus_different_ci_low"] = np.quantile(differences, 0.025)
        conditioned_frame.loc[mask, "same_minus_different_ci_high"] = np.quantile(
            differences, 0.975
        )
        conditioned_frame.loc[mask, "candidate_block_bootstrap_iterations"] = 10000
    return rollout, conditioned_frame


def _preupdate(
    cell: pd.DataFrame, sensitivity: pd.DataFrame, rollout: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [
        "student_entropy",
        "teacher_entropy",
        "student_margin",
        "teacher_margin",
        "student_teacher_jsd",
        "kd_loss",
        "gradient_norm",
        "completion_length",
    ]
    base = cell.sort_values("eta_requested").drop_duplicates(["cohort", "candidate_id", "state_id"])
    rows = []
    for (cohort, candidate), frame in base.groupby(["cohort", "candidate_id"]):
        by = frame.set_index("state_id")
        ssi = float(
            sensitivity.set_index(["cohort", "candidate_id"]).loc[
                (cohort, candidate), "ssi_mean_range"
            ]
        )
        for left, right in STATE_PAIRS:
            row: dict[str, Any] = {
                "cohort": cohort,
                "candidate_id": candidate,
                "left_state": left,
                "right_state": right,
                "ssi_mean_range": ssi,
            }
            for feature in features:
                row[f"abs_diff_{feature}"] = abs(
                    float(by.loc[left, feature]) - float(by.loc[right, feature])
                )
            rows.append(row)
    differences = pd.DataFrame(rows).merge(
        rollout[
            [
                "cohort",
                "candidate_id",
                "left_state",
                "right_state",
                "curve_utility_mae",
                "curve_sign_agreement",
                "curve_material_agreement",
                "edit_similarity",
            ]
        ],
        on=["cohort", "candidate_id", "left_state", "right_state"],
    )
    assoc = []
    for cohort, frame in differences.groupby("cohort"):
        for feature in features:
            x = frame[f"abs_diff_{feature}"]
            for target in ("curve_utility_mae", "ssi_mean_range", "edit_similarity"):
                rho, p = safe_spearman(x, frame[target])
                tau, _ = safe_kendall(x, frame[target])
                assoc.append(
                    {
                        "cohort": cohort,
                        "feature": feature,
                        "target": target,
                        "n": len(frame),
                        "spearman": rho,
                        "kendall_tau_b": tau,
                        "raw_p": p,
                        "family": "CORE",
                        "evidence_class": "POSTHOC_DERIVED",
                    }
                )
    associations = pd.DataFrame(assoc)
    associations["adjusted_p"] = adjust_pvalues(associations.raw_p.fillna(1).tolist(), "holm")
    associations["adjustment"] = "Holm"
    return differences, associations


def _adapter_distances() -> tuple[pd.DataFrame, pd.DataFrame]:
    from safetensors.numpy import load_file

    bridge = _read_json(ROOT / "artifacts/v3.4/bridge/BRIDGE_STATES.json")
    state_meta = {x["state_id"]: x for x in bridge["states"]}
    tensors: dict[str, dict[str, np.ndarray]] = {}
    for state in STATES:
        path = Path(state_meta[state]["adapter_path"]) / "adapter_model.safetensors"
        # The archived tree hash is verified by the checkpoint replay before this CPU read.
        tensors[state] = load_file(path)
    rows, layers = [], []
    for left, right in STATE_PAIRS:
        names = sorted(set(tensors[left]) & set(tensors[right]))
        dot = norm_l = norm_r = sq = 0.0
        for name in names:
            a, b = tensors[left][name].astype(np.float64), tensors[right][name].astype(np.float64)
            d = a - b
            an, bn = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            dn = float(np.linalg.norm(d))
            cosine = float(np.vdot(a.ravel(), b.ravel()) / (an * bn)) if an and bn else None
            projection = "q_proj" if "q_proj" in name else "v_proj" if "v_proj" in name else "other"
            layers.append(
                {
                    "left_state": left,
                    "right_state": right,
                    "tensor": name,
                    "projection": projection,
                    "l2": dn,
                    "cosine": cosine,
                    "relative_l2": dn / an if an else None,
                    "elements": a.size,
                    "evidence_class": "POSTHOC_DERIVED",
                }
            )
            dot += float(np.vdot(a.ravel(), b.ravel()))
            norm_l += an**2
            norm_r += bn**2
            sq += dn**2
        rows.append(
            {
                "left_state": left,
                "right_state": right,
                "global_l2": math.sqrt(sq),
                "cosine": dot / math.sqrt(norm_l * norm_r),
                "relative_l2": math.sqrt(sq / norm_l),
                "q_proj_l2": math.sqrt(
                    sum(
                        r["l2"] ** 2
                        for r in layers
                        if r["left_state"] == left
                        and r["right_state"] == right
                        and r["projection"] == "q_proj"
                    )
                ),
                "v_proj_l2": math.sqrt(
                    sum(
                        r["l2"] ** 2
                        for r in layers
                        if r["left_state"] == left
                        and r["right_state"] == right
                        and r["projection"] == "v_proj"
                    )
                ),
                "parameter_pair_n": 3,
                "inferential_correlation_prohibited": True,
                "evidence_class": "POSTHOC_DERIVED",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(layers)


def _bridge_trajectories() -> pd.DataFrame:
    rows = []
    for state in STATES:
        records = read_records(V34_HEAVY / "runs" / "bridge" / state / "trajectory.jsonl")
        loss = np.asarray([float(record["loss"]) for record in records])
        gradient = np.asarray([float(record["gradient_norm"]) for record in records])
        rows.append(
            {
                "state_id": state,
                "steps": len(records),
                "seed": records[0]["seed"],
                "first_loss": loss[0],
                "final_loss": loss[-1],
                "mean_loss": loss.mean(),
                "loss_slope": stats.linregress(np.arange(len(loss)), loss).slope,
                "first_gradient_norm": gradient[0],
                "final_gradient_norm": gradient[-1],
                "mean_gradient_norm": gradient.mean(),
                "gradient_slope": stats.linregress(np.arange(len(gradient)), gradient).slope,
                "data_order_sha256": canonical_sha256([record["example_id"] for record in records]),
                "evidence_class": "POSTHOC_DERIVED",
            }
        )
    return pd.DataFrame(rows)


def _shift(cell: pd.DataFrame, sensitivity: pd.DataFrame, rollout: pd.DataFrame) -> pd.DataFrame:
    candidate = cell.groupby(["cohort", "candidate_id"], as_index=False).agg(
        student_entropy=("student_entropy", "mean"),
        teacher_entropy=("teacher_entropy", "mean"),
        student_margin=("student_margin", "mean"),
        teacher_margin=("teacher_margin", "mean"),
        jsd=("student_teacher_jsd", "mean"),
        kd_loss=("kd_loss", "mean"),
        gradient_norm=("gradient_norm", "mean"),
        completion_length=("completion_length", "mean"),
    )
    candidate = candidate.merge(
        sensitivity[["cohort", "candidate_id", "ssi_mean_range"]], on=["cohort", "candidate_id"]
    )
    roll = rollout.groupby(["cohort", "candidate_id"], as_index=False).agg(
        rollout_disagreement=("edit_similarity", lambda x: 1 - float(np.mean(x)))
    )
    candidate = candidate.merge(roll, on=["cohort", "candidate_id"])
    rows = []
    for feature in [c for c in candidate.columns if c not in {"cohort", "candidate_id"}]:
        dev = candidate[candidate.cohort == "development"][feature]
        rep = candidate[candidate.cohort == "sealed_replication"][feature]
        test = stats.mannwhitneyu(dev, rep, alternative="two-sided")
        rows.append(
            {
                "feature": feature,
                "development_mean": dev.mean(),
                "replication_mean": rep.mean(),
                "smd": standardized_mean_difference(rep, dev),
                "raw_p": float(test.pvalue),
                "evidence_class": "POSTHOC_SENSITIVITY",
            }
        )
    result = pd.DataFrame(rows)
    result["bh_fdr"] = adjust_pvalues(result.raw_p.tolist(), "fdr_bh")
    return result


def _multiple_testing(
    pair_eta: pd.DataFrame, preupdate: pd.DataFrame, task: pd.DataFrame, shift: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for _, r in pair_eta.iterrows():
        rows.append(
            {
                "family": "CORE",
                "test": f"state_pair_eta_spearman|{r.cohort}|{r.left_state}-{r.right_state}|{r.eta}",
                "effect": r.spearman,
                "n": r.n,
                "raw_p": r.spearman_raw_p,
            }
        )
    for _, r in preupdate.iterrows():
        rows.append(
            {
                "family": "CORE",
                "test": f"preupdate|{r.cohort}|{r.feature}|{r.target}",
                "effect": r.spearman,
                "n": r.n,
                "raw_p": r.raw_p,
            }
        )
    for _, r in task[task.spearman_raw_p.notna()].iterrows():
        rows.append(
            {
                "family": "EXPLORATORY",
                "test": f"slice|{r.cohort}|{r.slice_type}|{r['slice']}|{r.left_state}-{r.right_state}|{r.eta}",
                "effect": r.spearman,
                "n": r.n,
                "raw_p": r.spearman_raw_p,
            }
        )
    for _, r in shift.iterrows():
        rows.append(
            {
                "family": "EXPLORATORY",
                "test": f"shift|{r.feature}",
                "effect": r.smd,
                "n": 256,
                "raw_p": r.raw_p,
            }
        )
    result = pd.DataFrame(rows)
    result["adjusted_p"] = np.nan
    result["method"] = ""
    for family, method in (("CORE", "holm"), ("EXPLORATORY", "fdr_bh")):
        mask = result.family == family
        result.loc[mask, "adjusted_p"] = adjust_pvalues(
            result.loc[mask, "raw_p"].fillna(1).tolist(), method
        )
        result.loc[mask, "method"] = "Holm" if method == "holm" else "BH-FDR"
    result["evidence_class"] = "POSTHOC_DERIVED"
    return result


def _influence(cell: pd.DataFrame) -> pd.DataFrame:
    rep = cell[cell.cohort == "sealed_replication"]

    def stats_for(frame: pd.DataFrame) -> tuple[float, float, float, float]:
        metrics = _state_pair_eta(frame, cohorts=("sealed_replication",))
        labels = []
        for _, cf in frame.groupby("candidate_id"):
            regimes = [
                regime(cf[cf.state_id == s].sort_values("eta_requested").utility_local.tolist(), 4)
                for s in STATES
            ]
            labels.append(np.mean([a == b for a, b in combinations(regimes, 2)]))
        return (
            float(metrics.spearman.median()),
            float(metrics.spearman.min()),
            float(np.mean(labels)),
            float(metrics.raw_sign_agreement.median()),
        )

    full = stats_for(rep)
    rows = []
    for candidate in sorted(rep.candidate_id.unique()):
        values = stats_for(rep[rep.candidate_id != candidate])
        rows.append(
            {
                "candidate_id": candidate,
                "delta_median_cross_state_spearman": values[0] - full[0],
                "delta_min_cross_state_spearman": values[1] - full[1],
                "delta_regime_agreement": values[2] - full[2],
                "delta_sign_agreement": values[3] - full[3],
                "max_absolute_influence": max(abs(values[i] - full[i]) for i in range(4)),
                "evidence_class": "POSTHOC_SENSITIVITY",
            }
        )
    return pd.DataFrame(rows).sort_values("max_absolute_influence", ascending=False)


def _simple_figures(tables: dict[str, pd.DataFrame]) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    outputs = []
    specs = [
        ("01_STATE_PAIR_ETA_SPEARMAN_DEV", "STATE_PAIR_ETA_METRICS", "spearman", "development"),
        (
            "02_STATE_PAIR_ETA_SPEARMAN_REP",
            "STATE_PAIR_ETA_METRICS",
            "spearman",
            "sealed_replication",
        ),
        ("03_KENDALL_REP", "STATE_PAIR_ETA_METRICS", "kendall_tau_b", "sealed_replication"),
        ("04_SIGN_AGREEMENT", "STATE_PAIR_ETA_METRICS", "raw_sign_agreement", None),
        ("05_CCC", "STATE_PAIR_ETA_METRICS", "ccc", None),
        ("06_KENDALL_W_BY_ETA", "KENDALL_W", "kendall_w", None),
        ("07_ICC_BY_ETA", "ICC_AGREEMENT", "icc_a1", None),
        ("08_PSEUDO_REPLICATION_ACTUAL", "PSEUDO_REPLICATION_SUMMARY", "actual_percentile", None),
        ("09_CP05_DEV_VS_REP", "DEV_REPLICATION_METRIC_GAP", "replication_minus_development", None),
        ("10_TASK_STATE_ETA_HEATMAP", "TASK_STATE_ETA_METRICS", "spearman", None),
        ("11_SSI_DISTRIBUTION", "STATE_SENSITIVITY", "ssi_mean_range", None),
        ("12_SSI_BY_TASK", "STATE_SENSITIVITY", "ssi_mean_range", None),
        ("13_VARIANCE_DECOMPOSITION", "VARIANCE_DECOMPOSITION", "variance_fraction", None),
        ("14_SAMPLED_UTILITY_CURVES", "CELL_CANONICAL", "utility_local", None),
        ("15_CURVE_SHAPE_TRANSITIONS", "CURVE_SHAPE_TRANSITIONS", "curve_shape_agreement", None),
        ("16_BEST_ETA_AGREEMENT", "BEST_ETA_STABILITY", "best_eta_exact_agreement", None),
        ("17_ONE_STEP_HEADROOM", "ONE_STEP_HEADROOM", "candidate_state_best_headroom", None),
        ("18_RESOLUTION_REPRODUCIBILITY", "RESOLUTION_STABILITY", "value", None),
        ("19_REGIME_S1_S2", "REGIME_TRANSITIONS", "count", None),
        ("20_REGIME_S1_S3", "REGIME_TRANSITIONS", "count", None),
        ("21_REGIME_S2_S3", "REGIME_TRANSITIONS", "count", None),
        ("22_ROLLOUT_SIMILARITY_UTILITY", "ROLLOUT_SIMILARITY", "curve_utility_mae", None),
        (
            "23_SAME_DIFFERENT_ROLLOUT",
            "ROLLOUT_CONDITIONED_STABILITY",
            "mean_absolute_utility_disagreement",
            None,
        ),
        ("24_PREUPDATE_SSI", "PREUPDATE_DIAGNOSTIC_ASSOCIATIONS", "spearman", None),
        ("25_ADAPTER_DISTANCE_MATRIX", "BRIDGE_PARAMETER_DISTANCE", "global_l2", None),
        ("26_LAYERWISE_ADAPTER_DISTANCE", "BRIDGE_LAYERWISE_DISTANCE", "l2", None),
        ("27_DEV_REP_FEATURE_SHIFT", "DEV_REPLICATION_FEATURE_SHIFT", "smd", None),
        (
            "28_EXPLANATORY_REPLICATION",
            "EXPLANATORY_MODEL_RESULTS",
            "replication_primary_metric",
            None,
        ),
        ("29_PERMUTATION_IMPORTANCE", "PERMUTATION_IMPORTANCE", "importance_mean", None),
        ("30_LEAVE_ONE_STATE_OUT", "LEAVE_ONE_STATE_OUT_RESULTS", "primary_metric", None),
    ]
    for title, key, y, cohort in specs:
        frame = tables.get(key, pd.DataFrame()).copy()
        if cohort is not None and "cohort" in frame:
            frame = frame[frame.cohort == cohort]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        if y in frame and len(frame):
            vals = pd.to_numeric(frame[y], errors="coerce").dropna()
            if len(vals):
                ax.plot(np.arange(len(vals)), vals.to_numpy(), marker="o", linewidth=1)
                ax.axhline(0, color="black", linewidth=0.5)
            else:
                ax.text(
                    0.5, 0.5, "Metric undefined / analysis not justified", ha="center", va="center"
                )
        else:
            ax.text(0.5, 0.5, "No eligible result", ha="center", va="center")
        ax.set_title(title.replace("_", " "))
        ax.set_ylabel(y)
        ax.set_xlabel("ordered analysis row")
        fig.tight_layout()
        path = FIGURES / f"{title}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        outputs.append(path)
    return outputs


def _resolution(
    pair_eta: pd.DataFrame, curves: pd.DataFrame, transitions: pd.DataFrame, best: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for cohort in pair_eta.cohort.unique():
        p = pair_eta[pair_eta.cohort == cohort]
        rows.extend(
            [
                {
                    "cohort": cohort,
                    "resolution": 1,
                    "target": "raw binary sign",
                    "metric": "agreement",
                    "value": p.raw_sign_agreement.mean(),
                },
                {
                    "cohort": cohort,
                    "resolution": 2,
                    "target": "3-class material sign",
                    "metric": "agreement",
                    "value": p.material_agreement.mean(),
                },
                {
                    "cohort": cohort,
                    "resolution": 3,
                    "target": "four-eta material sign path",
                    "metric": "exact path agreement",
                    "value": transitions[
                        transitions.cohort == cohort
                    ].material_sign_path_agreement.mean(),
                },
                {
                    "cohort": cohort,
                    "resolution": 4,
                    "target": "curve shape class",
                    "metric": "agreement",
                    "value": transitions[transitions.cohort == cohort].curve_shape_agreement.mean(),
                },
                {
                    "cohort": cohort,
                    "resolution": 5,
                    "target": "best eta",
                    "metric": "exact agreement",
                    "value": transitions[
                        transitions.cohort == cohort
                    ].best_eta_exact_agreement.mean(),
                },
                {
                    "cohort": cohort,
                    "resolution": 6,
                    "target": "candidate rank",
                    "metric": "Spearman",
                    "value": p.spearman.mean(),
                },
                {
                    "cohort": cohort,
                    "resolution": 7,
                    "target": "continuous magnitude",
                    "metric": "CCC",
                    "value": p.ccc.mean(),
                },
            ]
        )
    result = pd.DataFrame(rows)
    result["evidence_class"] = "POSTHOC_DERIVED"
    return result


def run_core() -> dict[str, pd.DataFrame]:
    replay = _source_replay()
    ART.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    HEAVY.mkdir(parents=True, exist_ok=True)
    freeze = _freeze()
    source_manifest = {
        "supplement_protocol_id": SUPPLEMENT_PROTOCOL_ID,
        "source_replay": replay,
        "source_tree": SOURCE_COMMIT,
        "master_sha256": sha256_file(MASTER),
        "frozen_definitions_sha256": sha256_file(
            ROOT / "research/v3.4-analysis-supplement/FROZEN_ANALYSIS_DEFINITIONS.json"
        ),
        "timestamp": now(),
    }
    atomic_json(ART / "SOURCE_MANIFEST.json", source_manifest)
    atomic_json(
        ART / "PROTOCOL_IDENTITY.json",
        {
            "protocol_id": SUPPLEMENT_PROTOCOL_ID,
            "source_protocol_id": SOURCE_PROTOCOL_ID,
            "source_tag": SOURCE_TAG,
            "source_commit": SOURCE_COMMIT,
            "branch": "v3.4-analysis-supplement",
            "master_sha256": sha256_file(MASTER),
        },
    )
    checkpoint(
        "V34AS-CP00_SOURCE_ARCHIVE_VALID",
        "PASS",
        [
            ART / "SOURCE_MANIFEST.json",
            ROOT / "research/v3.4-analysis-supplement/FROZEN_ANALYSIS_DEFINITIONS.json",
        ],
        replay,
    )
    cell, pair, candidate = _canonical()
    global_r, cp04_r, cp05_r = _cp_reconstruction(cell)
    tables = {
        "CELL_CANONICAL": cell,
        "PAIR_CANONICAL": pair,
        "CANDIDATE_CANONICAL": candidate,
        "GLOBAL_RECONSTRUCTION": global_r,
        "CP04_RECONSTRUCTION": cp04_r,
        "CP05_RECONSTRUCTION": cp05_r,
    }
    for name in ("GLOBAL_RECONSTRUCTION", "CP04_RECONSTRUCTION", "CP05_RECONSTRUCTION"):
        write_table(tables[name], name)
    checkpoint(
        "V34AS-CP01_CANONICAL_RECONSTRUCTION_VALID",
        "PASS",
        [
            HEAVY / "canonical/CELL_CANONICAL.parquet",
            HEAVY / "canonical/PAIR_CANONICAL.parquet",
            HEAVY / "canonical/canonical.duckdb",
            TABLES / "CP05_RECONSTRUCTION.parquet",
        ],
        {"cells": 3072, "pairs": 24576, "cp04": "PASS", "cp05": "FAIL"},
    )
    pair_eta = _state_pair_eta(cell)
    joint, icc_table, bland = _joint_and_icc(cell)
    gaps, pseudo = _replication_summary(cell, pair_eta)
    task = _task_slices(cell)
    sensitivity = _sensitivity(cell)
    tables.update(
        {
            "STATE_PAIR_ETA_METRICS": pair_eta,
            "KENDALL_W": joint,
            "ICC_AGREEMENT": icc_table,
            "BLAND_ALTMAN_SUMMARY": bland,
            "DEV_REPLICATION_METRIC_GAP": gaps,
            "PSEUDO_REPLICATION_SUMMARY": pseudo,
            "TASK_STATE_ETA_METRICS": task,
            "STATE_SENSITIVITY": sensitivity,
        }
    )
    for name in list(tables)[6:]:
        write_table(tables[name], name)
    checkpoint(
        "V34AS-CP02_STATE_REPRODUCIBILITY_DECOMPOSED",
        "PASS",
        [
            TABLES / "STATE_PAIR_ETA_METRICS.parquet",
            TABLES / "PSEUDO_REPLICATION_SUMMARY.parquet",
            TABLES / "STATE_SENSITIVITY.parquet",
        ],
        {
            "state_pair_eta_rows": len(pair_eta),
            "pseudo_iterations": 10000,
            "three_state_limitation": True,
        },
    )
    variance, mixed = _variance(cell)
    curves, best, curve_transitions, headroom = _curves_best_headroom(cell)
    regimes = _regimes(cell)
    resolution = _resolution(pair_eta, curves, curve_transitions, best)
    tables.update(
        {
            "VARIANCE_DECOMPOSITION": variance,
            "MIXED_MODEL_RESULTS": mixed,
            "CURVE_SHAPE": curves,
            "CURVE_SHAPE_TRANSITIONS": curve_transitions,
            "BEST_ETA_STABILITY": curve_transitions.copy(),
            "ONE_STEP_HEADROOM": headroom,
            "RESOLUTION_STABILITY": resolution,
            "REGIME_TRANSITIONS": regimes,
        }
    )
    for name in (
        "VARIANCE_DECOMPOSITION",
        "MIXED_MODEL_RESULTS",
        "CURVE_SHAPE",
        "CURVE_SHAPE_TRANSITIONS",
        "BEST_ETA_STABILITY",
        "ONE_STEP_HEADROOM",
        "RESOLUTION_STABILITY",
        "REGIME_TRANSITIONS",
    ):
        write_table(tables[name], name)
    checkpoint(
        "V34AS-CP03_VARIANCE_CURVE_REGIME_COMPLETE",
        "PASS",
        [
            TABLES / "VARIANCE_DECOMPOSITION.parquet",
            TABLES / "MIXED_MODEL_RESULTS.parquet",
            TABLES / "ONE_STEP_HEADROOM.parquet",
            TABLES / "REGIME_TRANSITIONS.parquet",
        ],
        {"mixedlm_fail_closed": True, "one_step_only": True},
    )
    rollout, conditioned = _rollout(cell, sensitivity)
    differences, associations = _preupdate(cell, sensitivity, rollout)
    adapter, layerwise = _adapter_distances()
    trajectories = _bridge_trajectories()
    shift = _shift(cell, sensitivity, rollout)
    tables.update(
        {
            "ROLLOUT_SIMILARITY": rollout,
            "ROLLOUT_CONDITIONED_STABILITY": conditioned,
            "PREUPDATE_FEATURE_DIFFERENCES": differences,
            "PREUPDATE_DIAGNOSTIC_ASSOCIATIONS": associations,
            "BRIDGE_PARAMETER_DISTANCE": adapter,
            "BRIDGE_LAYERWISE_DISTANCE": layerwise,
            "BRIDGE_TRAJECTORY_SUMMARY": trajectories,
            "DEV_REPLICATION_FEATURE_SHIFT": shift,
        }
    )
    for name in (
        "ROLLOUT_SIMILARITY",
        "ROLLOUT_CONDITIONED_STABILITY",
        "PREUPDATE_FEATURE_DIFFERENCES",
        "PREUPDATE_DIAGNOSTIC_ASSOCIATIONS",
        "BRIDGE_PARAMETER_DISTANCE",
        "BRIDGE_LAYERWISE_DISTANCE",
        "BRIDGE_TRAJECTORY_SUMMARY",
        "DEV_REPLICATION_FEATURE_SHIFT",
    ):
        write_table(tables[name], name)
    checkpoint(
        "V34AS-CP04_ROLLOUT_PARAMETER_MECHANISM_COMPLETE",
        "PASS",
        [
            TABLES / "ROLLOUT_CONDITIONED_STABILITY.parquet",
            TABLES / "BRIDGE_PARAMETER_DISTANCE.parquet",
            TABLES / "PREUPDATE_DIAGNOSTIC_ASSOCIATIONS.parquet",
        ],
        {
            "adapter_read": "CPU-only immutable safetensors",
            "parameter_pairs": 3,
            "causal_claim": False,
        },
    )
    influence = _influence(cell)
    ledger = _multiple_testing(pair_eta, associations, task, shift)
    tables.update({"INFLUENTIAL_CANDIDATES": influence, "MULTIPLE_TESTING_LEDGER": ledger})
    write_table(influence, "INFLUENTIAL_CANDIDATES")
    write_table(ledger, "MULTIPLE_TESTING_LEDGER")
    atomic_json(
        HEAVY / "RUN_METADATA.json",
        {
            "protocol_id": SUPPLEMENT_PROTOCOL_ID,
            "workers": min(8, max(1, (__import__("os").cpu_count() or 1) - 2)),
            "scientific_gpu_work": False,
            "model_execution": False,
            "protected_public_access": False,
            "frozen_definitions": freeze,
            "timestamp": now(),
        },
    )
    return tables
