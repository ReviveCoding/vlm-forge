from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.io import (
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    canonical_sha256,
    sha256_file,
)
from vlmforge.paths import heavy_root, repo_root

DECISIONS = {"PASS", "ITERATE", "RETAIN", "BLOCKED", "INVALID", "RESOURCE_REVIEW"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def protocol_identity() -> dict[str, str]:
    root = repo_root()
    files = [root / "research/protocol.yaml", root / "research/experiment_matrix.yaml"]
    hashes = {str(p.relative_to(root)): sha256_file(p) for p in files}
    return {"protocol_id": canonical_sha256(hashes), "files": json.dumps(hashes, sort_keys=True)}


def git_info() -> tuple[str, str]:
    root = repo_root()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"], cwd=root, check=True, capture_output=True, text=True
    ).stdout
    return commit, status


def free_gib(path: Path) -> float:
    return round(shutil.disk_usage(path).free / (1024**3), 3)


def create_checkpoint(
    checkpoint_id: str,
    decision: str,
    reason: str,
    completed_phases: list[str],
    next_checkpoint: str | None,
    next_actions: list[str],
    extra: dict[str, Any] | None = None,
) -> Path:
    if decision not in DECISIONS:
        raise ValueError(f"Unsupported decision: {decision}")
    root = repo_root()
    cp_root = root / "artifacts/checkpoints"
    attempts = sorted(cp_root.glob(f"{checkpoint_id}_attempt_*"))
    attempt = len(attempts) + 1
    name = f"{checkpoint_id}_attempt_{attempt:02d}"
    target = cp_root / name
    if target.exists():
        raise FileExistsError(target)
    cp_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=cp_root))
    proto = protocol_identity()
    commit, status = git_info()
    now = utc_now()
    payload: dict[str, Any] = {
        "checkpoint_id": checkpoint_id,
        "checkpoint_attempt": attempt,
        "protocol_id": proto["protocol_id"],
        "timestamp_start": now,
        "timestamp_end": now,
        "elapsed_wall_hours": 0.0,
        "gpu_hours_total": 0.0,
        "git_commit": commit,
        "working_tree_status": status,
        "environment_hash": None,
        "scientific_backend": None,
        "student_model": None,
        "teacher_model": None,
        "completed_phases": completed_phases,
        "failed_phases": [],
        "blocked_phases": [],
        "critical_metrics_available": [],
        "windows_free_gib": free_gib(root),
        "wsl_free_gib": free_gib(heavy_root()),
        "latest_training_checkpoints": [],
        "artifact_hashes": {},
        "decision": decision,
        "decision_reason": reason,
        "next_checkpoint": next_checkpoint,
        "next_actions": next_actions,
        "projected_remaining_gpu_hours": None,
        "projected_remaining_wall_hours": None,
    }
    if extra:
        payload.update(extra)
    atomic_write_json(temporary / "checkpoint.json", payload)
    atomic_write_text(temporary / "summary.md", f"# {name}\n\nDecision: {decision}\n\n{reason}\n")
    manifest = {
        filename: sha256_file(temporary / filename)
        for filename in ["checkpoint.json", "summary.md"]
    }
    atomic_write_json(temporary / "artifact_manifest.json", manifest)
    sums = "".join(f"{digest}  {filename}\n" for filename, digest in sorted(manifest.items()))
    atomic_write_text(temporary / "SHA256SUMS.txt", sums)
    os.replace(temporary, target)
    latest = {
        "checkpoint_id": checkpoint_id,
        "attempt": attempt,
        "path": str(target.relative_to(root)),
        "decision": decision,
        "protocol_id": proto["protocol_id"],
    }
    atomic_write_json(cp_root / "LATEST.json", latest)
    append_jsonl(cp_root / "CHECKPOINT_LEDGER.jsonl", {**latest, "timestamp": now})
    return target


def validate_latest() -> tuple[bool, list[str]]:
    root = repo_root()
    latest_path = root / "artifacts/checkpoints/LATEST.json"
    if not latest_path.exists():
        return False, ["No project checkpoint exists"]
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    directory = root / latest["path"]
    manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
    errors = [name for name, digest in manifest.items() if sha256_file(directory / name) != digest]
    return not errors, errors
