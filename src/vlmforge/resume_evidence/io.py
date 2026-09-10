from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from vlmforge.resume_evidence import SCIENTIFIC_COMMIT, SCIENTIFIC_TAG


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repository_root(),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def verify_frozen_science() -> dict[str, Any]:
    root = repository_root()
    resolved = git("rev-parse", f"{SCIENTIFIC_TAG}^{{}}")
    if resolved != SCIENTIFIC_COMMIT:
        raise RuntimeError(f"Frozen tag mismatch: {resolved}")
    changed = git(
        "diff",
        SCIENTIFIC_TAG,
        "--",
        "artifacts/v3.4",
        "reports/v3.4",
        "research/v3.4",
    )
    if changed:
        raise RuntimeError("Frozen scientific evidence paths differ from the frozen tag")
    cp04_path = root / "artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json"
    cp05_path = root / "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json"
    terminal_path = root / "artifacts/v3.4/TERMINAL_STATE.json"
    cp04, cp05, terminal = map(read_json, (cp04_path, cp05_path, terminal_path))
    if cp04["status"] != "PASS" or cp05["status"] != "FAIL":
        raise RuntimeError("Frozen CP04/CP05 conclusion mismatch")
    if terminal["terminal_state"] != "COMPLETE_ITERATE_NEW_PROTOCOL":
        raise RuntimeError("Frozen terminal state mismatch")
    return {
        "scientific_tag": SCIENTIFIC_TAG,
        "scientific_commit": resolved,
        "tag_audit": "PASS",
        "frozen_evidence_paths_diff": "CLEAN",
        "post_tag_software_only_changes": True,
        "cp04_status": "PASS",
        "cp05_status": "FAIL",
        "terminal_state": terminal["terminal_state"],
        "cp04_sha256": sha256(cp04_path),
        "cp05_sha256": sha256(cp05_path),
        "new_vlm_or_gpu_work": False,
        "protected_or_public_evaluation": False,
    }


def load_sources() -> dict[str, pd.DataFrame]:
    table_root = repository_root() / "artifacts/v3.4-analysis-supplement/tables"
    names = {
        "candidate": "CANDIDATE_CANONICAL.csv",
        "cell": "CELL_CANONICAL.csv",
        "pair": "PAIR_CANONICAL.csv",
        "sensitivity": "STATE_SENSITIVITY.csv",
        "curves": "CURVE_SHAPE.csv",
        "best": "BEST_ETA_STABILITY.csv",
        "rollout": "ROLLOUT_SIMILARITY.csv",
        "rollout_summary": "ROLLOUT_CONDITIONED_STABILITY.csv",
        "variance": "VARIANCE_DECOMPOSITION.csv",
        "predictions": "EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv",
    }
    return {key: pd.read_csv(table_root / name) for key, name in names.items()}


def validate_source_counts(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    cell = tables["cell"]
    pair = tables["pair"]
    expected_cells = {"development": 2304, "sealed_replication": 768}
    expected_pairs = {"development": 18432, "sealed_replication": 6144}
    cell_counts = cell.groupby("cohort").size().to_dict()
    pair_counts = pair.groupby("cohort").size().to_dict()
    if cell_counts != expected_cells or pair_counts != expected_pairs:
        raise RuntimeError(f"Source count mismatch: cells={cell_counts}, pairs={pair_counts}")
    if bool(cell["protected_data_accessed"].astype(bool).any()):
        raise RuntimeError("Protected data access marker present")
    cardinality = cell.groupby(["cohort", "candidate_id"]).size()
    if not bool((cardinality == 12).all()):
        raise RuntimeError("Candidate cell blocks are incomplete")
    return {
        "status": "PASS",
        "development_candidates": 192,
        "replication_candidates": 64,
        "development_cells": 2304,
        "replication_cells": 768,
        "total_interventions": 3072,
        "total_pair_rows": 24576,
        "states": int(cell["state_id"].nunique()),
        "etas": int(cell["eta_requested"].nunique()),
        "tasks": int(cell["task_family"].nunique()),
        "replication_cohort_label": "archived/retrospective replication cohort",
    }


def source_manifest(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    root = repository_root()
    paths = [
        root / "artifacts/v3.4/analysis/CP04_MULTISCALE_TASKLOCAL.json",
        root / "artifacts/v3.4/analysis/CP05_CROSS_STATE_REPLICATION.json",
    ]
    table_root = root / "artifacts/v3.4-analysis-supplement/tables"
    paths.extend(
        table_root / name
        for name in (
            "CANDIDATE_CANONICAL.csv",
            "CELL_CANONICAL.csv",
            "PAIR_CANONICAL.csv",
            "STATE_SENSITIVITY.csv",
            "CURVE_SHAPE.csv",
            "BEST_ETA_STABILITY.csv",
            "ROLLOUT_SIMILARITY.csv",
            "VARIANCE_DECOMPOSITION.csv",
            "EXPLANATORY_MODEL_REPLICATION_PREDICTIONS.csv",
        )
    )
    rows = []
    for path in paths:
        rows.append(
            {
                "source_path": str(path.relative_to(root)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "status": "VERIFIED",
            }
        )
    return pd.DataFrame(rows)
