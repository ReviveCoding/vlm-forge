from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from vlmforge.io import sha256_file
from vlmforge.v34.control import (
    ART,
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
from vlmforge.v34.utility import ETAS, STATE_IDS, load_data, read_records, validate_prefix


def canonicalize(cohort: str, records: list[dict[str, Any]], directory: Path) -> dict[str, str]:
    cell_rows = [
        {key: value for key, value in record.items() if key != "pair_losses"} for record in records
    ]
    pair_rows = [
        {
            "protocol_id": record["protocol_id"],
            "cohort": cohort,
            "candidate_id": record["candidate_id"],
            "state_id": record["state_id"],
            "eta_requested": record["eta_requested"],
            **pair,
        }
        for record in records
        for pair in record["pair_losses"]
    ]
    cells = pd.DataFrame(cell_rows)
    pairs = pd.DataFrame(pair_rows)
    cells_path = directory / "cells.parquet"
    pairs_path = directory / "pairs.parquet"
    database = directory / "canonical.duckdb"
    cells.to_parquet(cells_path, index=False)
    pairs.to_parquet(pairs_path, index=False)
    connection = duckdb.connect(str(database))
    connection.execute("CREATE OR REPLACE TABLE cells AS SELECT * FROM cells")
    connection.execute("CREATE OR REPLACE TABLE pairs AS SELECT * FROM pairs")
    connection.close()
    return {
        "transactions_jsonl_sha256": sha256_file(directory / "transactions.jsonl"),
        "cells_parquet_sha256": sha256_file(cells_path),
        "pairs_parquet_sha256": sha256_file(pairs_path),
        "duckdb_sha256": sha256_file(database),
    }


def main() -> None:
    verify_context()
    require("V34-CP02_DATA_STATE_NEIGHBORHOOD_FROZEN")
    cohort = "qualification"
    _, mappings = load_data(cohort)
    directory = heavy() / "evidence" / cohort
    raw = directory / "transactions.jsonl"
    records = read_records(raw)
    validate_prefix(records, mappings, cohort)
    planned = len(mappings) * len(STATE_IDS) * len(ETAS)
    if len(records) != planned or planned != 96:
        raise RuntimeError(f"CP03 requires all 96 qualification cells, found {len(records)}")
    keys = [
        (record["candidate_id"], record["state_id"], float(record["eta_requested"]))
        for record in records
    ]
    if len(set(keys)) != planned:
        raise RuntimeError("Duplicate CP03 transaction keys")
    rollout_fields = [
        "completion_token_ids",
        "logits_sha256",
        "kd_loss",
        "gradient_norm",
        "student_entropy",
        "student_margin",
        "teacher_entropy",
        "teacher_margin",
        "student_teacher_jsd",
        "first_token_agreement",
    ]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault((record["candidate_id"], record["state_id"]), []).append(record)
    if any(
        any(item[field] != group[0][field] for item in group[1:])
        for group in grouped.values()
        for field in rollout_fields
    ):
        raise RuntimeError("Shared-rollout identity changed across eta or recovery boundary")
    for record in records:
        pair_mean = sum(float(pair["improvement"]) for pair in record["pair_losses"]) / 8
        if (
            len(record["pair_losses"]) != 8
            or abs(pair_mean - float(record["utility_local"])) > 1e-12
            or int(record["h_local_same_task_count"]) != 8
            or bool(record["h_local_cross_task_fallback"])
            or float(record["eta_relative_error"]) > 0.01
            or not bool(record["restoration_exact"])
            or not math.isfinite(float(record["utility_local"]))
            or sha256_file(Path(record["logits_path"])) != record["logits_sha256"]
        ):
            raise RuntimeError(f"CP03 transaction integrity failure: {record['record_hash']}")
    phases = sorted((heavy() / "phases").glob("utility_qualification_attempt_*"))
    if len(phases) < 2:
        raise RuntimeError("CP03 requires a bounded interruption and a separate resume phase")
    starts = [read(path / "START.json") for path in phases]
    ends = [read(path / "END.json") for path in phases]
    if (
        starts[-2]["validated_prefix_transactions"] != 0
        or starts[-2]["max_new_transactions"] is None
        or starts[-1]["validated_prefix_transactions"] <= 0
        or ends[-2]["status"] != "PARTIAL_COMPLETE"
        or ends[-1]["status"] != "COMPLETE"
    ):
        raise RuntimeError("CP03 interruption/restart lifecycle was not demonstrated")
    hashes = canonicalize(cohort, records, directory)
    telemetry_paths = [Path(item["telemetry"]) for item in starts]
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "status": "PASS",
        "qualification_candidates": 8,
        "states": STATE_IDS,
        "etas": ETAS,
        "transactions": len(records),
        "pair_rows": len(records) * 8,
        "exact_restoration": True,
        "append_hash_replay": True,
        "bounded_interruption_restart": True,
        "transaction_ordering": "commit_after_all_eight_post_losses_norm_and_restoration",
        "maximum_eta_relative_error": max(
            float(record["eta_relative_error"]) for record in records
        ),
        "canonical_hashes": hashes,
        "phase_paths": [str(path) for path in phases],
        "telemetry": [{"path": str(path), "sha256": sha256_file(path)} for path in telemetry_paths],
        "duplicate_gpu_owner": False,
        "qualification_rows_excluded_from_science": True,
        "protected_data_accessed": False,
        **storage(),
    }
    output = ART / "recovery/PROCESS_RECOVERY_QUALIFICATION.json"
    write_once(output, result)
    checkpoint_paths = [
        output,
        raw,
        directory / "cells.parquet",
        directory / "pairs.parquet",
        directory / "canonical.duckdb",
    ]
    for phase, telemetry in zip(phases, telemetry_paths, strict=True):
        checkpoint_paths.extend([phase / "START.json", phase / "END.json", telemetry])
    checkpoint(
        "V34-CP03_MEASUREMENT_RECOVERY_VALID",
        "PASS",
        "All 8 outcome-blind qualification candidates completed 3 states x 4 eta with "
        "exact restoration, normalized-update tolerance, pair aggregation, append/hash "
        "replay, and a bounded partial-run/resume demonstration under exclusive GPU telemetry.",
        checkpoint_paths,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
