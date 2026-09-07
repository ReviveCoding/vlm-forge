from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.io import append_jsonl, atomic_write_json, atomic_write_text, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.v32.identity import identity, repository_root

DECISIONS = {"PASS", "ITERATE", "RETAIN", "BLOCKED", "INVALID", "RESOURCE_REVIEW"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _free_gib(path: Path) -> float:
    return round(shutil.disk_usage(path).free / (1024**3), 3)


def _git_state() -> tuple[str, str, str]:
    root = repo_root()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    branch = subprocess.run(
        ["git", "branch", "--show-current"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit, branch, status


def create(
    checkpoint_id: str,
    decision: str,
    reason: str,
    completed_phases: list[str],
    next_checkpoint: str | None,
    artifact_paths: list[Path],
    extra: dict[str, Any] | None = None,
) -> Path:
    if decision not in DECISIONS:
        raise ValueError(decision)
    root = repo_root()
    cp_root = repository_root() / "checkpoints"
    cp_root.mkdir(parents=True, exist_ok=True)
    attempts = sorted(cp_root.glob(f"{checkpoint_id}_attempt_*"))
    attempt = len(attempts) + 1
    name = f"{checkpoint_id}_attempt_{attempt:02d}"
    target = cp_root / name
    if target.exists():
        raise FileExistsError(target)
    temporary = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=cp_root))
    now = utc_now()
    commit, branch, status = _git_state()
    protocol = identity()
    resolved_artifacts = [path if path.is_absolute() else root / path for path in artifact_paths]
    hashes = {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(resolved_artifacts)
        if path.is_file()
    }
    payload: dict[str, Any] = {
        "schema_version": 1,
        "project": "VLM-Forge 3.2",
        "checkpoint_id": checkpoint_id,
        "checkpoint_attempt": attempt,
        "protocol_id": protocol["protocol_id"],
        "timestamp_start": now,
        "timestamp_end": now,
        "git_commit": commit,
        "git_branch": branch,
        "working_tree_status": status,
        "completed_phases": completed_phases,
        "failed_phases": [],
        "blocked_phases": [],
        "artifact_hashes": hashes,
        "windows_free_gib": _free_gib(root),
        "heavy_free_gib": _free_gib(heavy_root()),
        "storage_floors_pass": _free_gib(root) >= 15 and _free_gib(heavy_root()) >= 100,
        "decision": decision,
        "decision_reason": reason,
        "next_checkpoint": next_checkpoint,
        "evidence_namespace": str(heavy_root() / "v3.2/evidence" / protocol["protocol_id"]),
        "protected_namespace": str(heavy_root() / "v3.2/protected" / protocol["protocol_id"]),
    }
    if extra:
        payload.update(extra)
    atomic_write_json(temporary / "checkpoint.json", payload)
    atomic_write_text(
        temporary / "summary.md",
        f"# {name}\n\nDecision: {decision}\n\n{reason}\n",
    )
    manifest = {
        filename: sha256_file(temporary / filename)
        for filename in ("checkpoint.json", "summary.md")
    }
    atomic_write_json(temporary / "artifact_manifest.json", manifest)
    atomic_write_text(
        temporary / "SHA256SUMS.txt",
        "".join(f"{digest}  {filename}\n" for filename, digest in sorted(manifest.items())),
    )
    os.replace(temporary, target)
    latest = {
        "checkpoint_id": checkpoint_id,
        "attempt": attempt,
        "path": str(target.relative_to(root)),
        "decision": decision,
        "protocol_id": protocol["protocol_id"],
        "timestamp": now,
    }
    atomic_write_json(cp_root / "LATEST.json", latest)
    append_jsonl(cp_root / "CHECKPOINT_LEDGER.jsonl", latest)
    return target


def validate(path: Path) -> list[str]:
    manifest = json.loads((path / "artifact_manifest.json").read_text(encoding="utf-8"))
    return [
        filename
        for filename, expected in manifest.items()
        if not (path / filename).is_file() or sha256_file(path / filename) != expected
    ]
