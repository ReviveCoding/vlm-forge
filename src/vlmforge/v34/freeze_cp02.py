from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image

from vlmforge.io import canonical_sha256, sha256_file
from vlmforge.v32.stochastic import _adapter_hash
from vlmforge.v33.data import image_signature
from vlmforge.v34.control import (
    ART,
    MASTER,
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
from vlmforge.v34.data import choose_local

CONTRACTS = [
    ROOT / "research/v3.4/protocol.yaml",
    ROOT / "research/v3.4/UTILITY_TARGET.yaml",
    ROOT / "research/v3.4/NEIGHBORHOOD_CONTRACT.yaml",
    ROOT / "research/v3.4/BRIDGE_STATE_CONTRACT.yaml",
    ROOT / "research/v3.4/MULTISCALE_GATE.yaml",
    ROOT / "research/v3.4/CROSS_STATE_GATE.yaml",
    ROOT / "research/v3.4/ORACLE_ENDPOINT.yaml",
    ROOT / "research/v3.4/LEARNED_POLICY_GATE.yaml",
    ROOT / "research/v3.4/LONG_HORIZON_GATE.yaml",
    ROOT / "configs/v3.4/backend.yaml",
    ROOT / "configs/v3.4/data.yaml",
]


def tree_hash(directory: Path) -> dict[str, Any]:
    files = {
        str(path.relative_to(directory)): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
    return {"files": files, "sha256": canonical_sha256(files)}


def freeze_recovery_neighborhoods(data_dir: Path) -> Path:
    output = data_dir / "RECOVERY_NEIGHBORHOODS.json"
    if output.exists():
        return output
    frame = pd.read_parquet(data_dir / "rows.parquet")
    qualification = frame[frame.split_role == "recovery_qualification"].to_dict("records")
    pool = frame[frame.split_role == "task_local_neighbor_pool"].to_dict("records")
    wanted = {str(row["example_id"]) for row in [*qualification, *pool]}
    signatures = {}
    for row in frame[frame.example_id.isin(wanted)].itertuples():
        with Image.open(str(row.image_path)) as image:
            signatures[str(row.example_id)] = image_signature(image)
    mappings = []
    for candidate in qualification:
        chosen, fallback = choose_local(candidate, pool, signatures, 3400303)
        neighbor_ids = [str(row["example_id"]) for row in chosen]
        mappings.append(
            {
                "candidate_id": candidate["example_id"],
                "state_scale_cells": 12,
                "h_local_ids": neighbor_ids,
                "h_local_hash": canonical_sha256(neighbor_ids),
                "adjacent_difficulty_fallback": fallback,
            }
        )
    if len(mappings) != 8:
        raise RuntimeError("CP03 requires exactly eight qualification candidates")
    write_once(
        output,
        {
            **identity(),
            "frozen_at": now(),
            "scientific_cohort": False,
            "utility_results_included_in_science": False,
            "mappings": mappings,
        },
    )
    return output


def main() -> None:
    verify_context()
    require("V34-CP01_BACKEND_LICENSE_REQUALIFIED")
    pointer = read(ART / "data/FORGEMM_V34.json")
    data_dir = Path(pointer["path"])
    for name, key in [
        ("rows.parquet", "rows_sha256"),
        ("canonical.duckdb", "duckdb_sha256"),
        ("NEIGHBORHOODS.json", "neighborhoods_sha256"),
        ("DATA_AUDIT.json", "audit_sha256"),
    ]:
        if sha256_file(data_dir / name) != pointer[key]:
            raise RuntimeError(f"CP02 data identity mismatch: {name}")
    audit = read(data_dir / "DATA_AUDIT.json")
    if audit["status"] != "PASS" or audit["violations"]:
        raise RuntimeError("CP02 data audit did not pass")
    recovery_mapping = freeze_recovery_neighborhoods(data_dir)
    contract = yaml.safe_load((ROOT / "research/v3.4/BRIDGE_STATE_CONTRACT.yaml").read_text())
    bridge_results = []
    for state in contract["states"]:
        result_path = heavy() / "runs/bridge" / state["id"] / "result.json"
        result = read(result_path)
        if (
            result["status"] != "PASS"
            or result["seed"] != state["seed"]
            or result["optimizer_updates"] != 64
            or result["adapter_hash"] != _adapter_hash(Path(result["adapter_path"]))
            or not result["save_reload_generation_equal"]
            or not result["save_reload_trainable_hash_equal"]
            or not all(math.isfinite(float(value)) for value in result["losses"])
        ):
            raise RuntimeError(f"Bridge validation failure: {state['id']}")
        bridge_results.append(result)
    if len({item["adapter_hash"] for item in bridge_results}) != 3:
        raise RuntimeError("Bridge adapters are not independently distinct")
    if len({item["data_order_hash"] for item in bridge_results}) != 3:
        raise RuntimeError("Bridge data orders are not independently distinct")
    phase = sorted((heavy() / "phases").glob("bridge_attempt_*"))[-1]
    phase_end = read(phase / "END.json")
    if phase_end["status"] != "PASS" or phase_end["exit_status"] != 0:
        raise RuntimeError("Bridge GPU phase did not complete")
    telemetry = Path(phase_end["telemetry"])
    freeze_paths = [MASTER, *CONTRACTS, data_dir / "rows.parquet", data_dir / "canonical.duckdb"]
    freeze_paths.extend(
        [
            data_dir / "NEIGHBORHOODS.json",
            data_dir / "RECOVERY_NEIGHBORHOODS.json",
            data_dir / "DATA_AUDIT.json",
        ]
    )
    hashes = {str(path.resolve()): sha256_file(path) for path in freeze_paths}
    adapter_trees = {
        item["state_id"]: tree_hash(Path(item["adapter_path"])) for item in bridge_results
    }
    bridge_summary = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "status": "PASS",
        "states": bridge_results,
        "adapter_trees": adapter_trees,
        "distinct_adapter_hashes": True,
        "distinct_data_order_hashes": True,
        "equal_training_budget": True,
        "protected_data_used": False,
        "gpu_phase": str(phase),
        "gpu_phase_end_sha256": sha256_file(phase / "END.json"),
        "telemetry": str(telemetry),
        "telemetry_sha256": sha256_file(telemetry),
    }
    bridge_output = ART / "bridge/BRIDGE_STATES.json"
    write_once(bridge_output, bridge_summary)
    freeze = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "status": "FROZEN_BEFORE_UTILITY_LABELS",
        "hashes": hashes,
        "hash_set_sha256": canonical_sha256(hashes),
        "adapter_trees": adapter_trees,
        "candidate_order_sha256": canonical_sha256(
            [
                item["candidate_id"]
                for item in read(data_dir / "NEIGHBORHOODS.json")["mappings"]
            ]
        ),
        "development_candidates": 192,
        "sealed_replication_candidates": 64,
        "bridge_states": ["S1", "S2", "S3"],
        "etas": [0.005, 0.01, 0.02, 0.04],
        "material_threshold": 0.001,
        "cp04_cp05_thresholds_frozen": True,
        "statistics_frozen": True,
        "recovery_semantics_frozen": True,
        "utility_labels_present_at_freeze": False,
        "protected_data_accessed": False,
        **storage(),
    }
    freeze_output = ART / "frozen/PREMEASUREMENT_FREEZE.json"
    write_once(freeze_output, freeze)
    checkpoint(
        "V34-CP02_DATA_STATE_NEIGHBORHOOD_FROZEN",
        "PASS",
        "Fresh ForgeMM V3.4 data, balanced 192/64 candidate cohorts, exact strict "
        "same-task H_local mappings, secondary H_cross mappings, three independently "
        "trained matched bridge states, four eta values, materiality threshold, recovery "
        "semantics, statistics, and CP04/CP05 gates frozen before utility labels.",
        [
            ART / "data/FORGEMM_V34.json",
            bridge_output,
            freeze_output,
            data_dir / "DATA_AUDIT.json",
            data_dir / "NEIGHBORHOODS.json",
            recovery_mapping,
            phase / "START.json",
            phase / "END.json",
            telemetry,
            *CONTRACTS,
        ],
    )
    print(json.dumps({"status": "PASS", "freeze": str(freeze_output)}, indent=2))


if __name__ == "__main__":
    main()
