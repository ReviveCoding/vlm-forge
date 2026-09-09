from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

from vlmforge.io import (
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    canonical_sha256,
    sha256_file,
)

ROOT = Path("/mnt/c/Users/bjw-0/Downloads/vlm-forge")
HEAVY_ROOT = Path(os.environ.get("VLMFORGE_HEAVY_ROOT", "/home/bjw-0/vlm-forge-heavy"))
ART = ROOT / "artifacts/v3.4"
REPORT = ROOT / "reports/v3.4"
MASTER = ROOT / "VLMFORGE_CODEX_MASTER_V3_4.md"
BRANCH = "v3.4-followup"
START_TAG = "vlm-forge-v3.3-analysis-supplement-v1"
TAGS = {
    "vlm-forge-v3.1.0": "9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971",
    "vlm-forge-v3.2.0": "0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4",
    "vlm-forge-v3.3.0": "e893572f694e95c582606a1bc414bf38b4fb5f6a",
    START_TAG: "26b6cc5071b303c35d280a7290f471b1c2146f15",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text()))


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def storage() -> dict[str, float]:
    result = {
        "windows_free_gib": shutil.disk_usage(ROOT).free / 2**30,
        "heavy_free_gib": shutil.disk_usage(HEAVY_ROOT).free / 2**30,
    }
    if result["windows_free_gib"] < 15 or result["heavy_free_gib"] < 100:
        raise RuntimeError(f"Storage floor violation: {result}")
    return result


def identity() -> dict[str, Any]:
    master_hash = sha256_file(MASTER)
    source = {
        "project": "VLM-Forge 3.4",
        "protocol_version": "3.4",
        "master_sha256": master_hash,
        "source_tag": START_TAG,
        "source_commit": TAGS[START_TAG],
        "branch": BRANCH,
    }
    result = {**source, "protocol_id": canonical_sha256(source)}
    existing = ART / "PROTOCOL_IDENTITY.json"
    if existing.exists() and read(existing) != result:
        raise RuntimeError("V3.4 protocol identity bytes changed")
    return result


def heavy() -> Path:
    return HEAVY_ROOT / "v3.4" / str(identity()["protocol_id"])


def write_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload)


def verify_context() -> None:
    if git("rev-parse", "--show-toplevel") != str(ROOT):
        raise RuntimeError("Wrong repository")
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("Wrong branch")
    for tag, commit in TAGS.items():
        if git("rev-parse", f"{tag}^{{}}") != commit:
            raise RuntimeError(f"Historical tag changed: {tag}")
    storage()


def require(checkpoint_id: str) -> dict[str, Any]:
    attempts = sorted((ART / "checkpoints").glob(f"{checkpoint_id}_attempt_*/checkpoint.json"))
    if not attempts:
        raise RuntimeError(f"Requires {checkpoint_id} PASS")
    record = read(attempts[-1])
    if record["decision"] != "PASS" or record["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError(f"{checkpoint_id} did not pass under this protocol")
    manifest = read(attempts[-1].parent / "artifact_manifest.json")
    for name, digest in manifest.items():
        if sha256_file(attempts[-1].parent / name) != digest:
            raise RuntimeError(f"Checkpoint mutation: {name}")
    for name, digest in record["artifact_hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise RuntimeError(f"Evidence mutation: {name}")
    return record


def checkpoint(
    checkpoint_id: str,
    decision: str,
    reason: str,
    paths: list[Path],
    extra: dict[str, Any] | None = None,
) -> Path:
    verify_context()
    parent = ART / "checkpoints"
    parent.mkdir(parents=True, exist_ok=True)
    attempt = len(list(parent.glob(f"{checkpoint_id}_attempt_*"))) + 1
    target = parent / f"{checkpoint_id}_attempt_{attempt:02d}"
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=parent))
    payload = {
        **identity(),
        "checkpoint_id": checkpoint_id,
        "attempt": attempt,
        "decision": decision,
        "reason": reason,
        "timestamp": now(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "artifact_hashes": {str(path.resolve()): sha256_file(path) for path in paths},
        "protected_data_accessed": False,
        **storage(),
        **(extra or {}),
    }
    atomic_write_json(temporary / "checkpoint.json", payload)
    atomic_write_json(
        temporary / "artifact_manifest.json",
        {"checkpoint.json": sha256_file(temporary / "checkpoint.json")},
    )
    os.rename(temporary, target)
    pointer = {
        **identity(),
        "path": str(target),
        "decision": decision,
        "checkpoint_id": checkpoint_id,
    }
    atomic_write_json(parent / "LATEST.json", pointer)
    append_jsonl(parent / "CHECKPOINT_LEDGER.jsonl", pointer)
    atomic_write_text(
        REPORT / "CHECKPOINT_STATUS.md",
        f"# VLM-Forge 3.4 status\n\n{checkpoint_id}: {decision}\n\n{reason}\n",
    )
    return target
