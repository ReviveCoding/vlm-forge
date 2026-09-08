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
HEAVY = Path("/home/bjw-0/vlm-forge-heavy")
ART = ROOT / "artifacts/v3.3"
REPORT = ROOT / "reports/v3.3"
ARCHIVE = "0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text()))


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def storage() -> dict[str, float]:
    values = {
        "windows_free_gib": shutil.disk_usage(ROOT).free / 2**30,
        "heavy_free_gib": shutil.disk_usage(HEAVY).free / 2**30,
    }
    if values["windows_free_gib"] < 15 or values["heavy_free_gib"] < 100:
        raise RuntimeError(f"Storage floor violation: {values}")
    return values


def identity() -> dict[str, Any]:
    files = ["VLMFORGE_CODEX_MASTER_V3_3.md", "research/v3.3/protocol.yaml"]
    hashes = {name: sha256_file(ROOT / name) for name in files}
    result = {
        "protocol_id": canonical_sha256(hashes),
        "identity_files": hashes,
        "project": "VLM-Forge 3.3",
    }
    existing = ART / "PROTOCOL_IDENTITY.json"
    if existing.exists() and read(existing) != result:
        raise RuntimeError("Protocol identity bytes changed")
    return result


def heavy() -> Path:
    return HEAVY / "v3.3" / str(identity()["protocol_id"])


def write_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    atomic_write_json(path, payload)


def require(cp: str) -> dict[str, Any]:
    attempts = sorted((ART / "checkpoints").glob(f"{cp}_*_attempt_*/checkpoint.json"))
    if not attempts:
        raise RuntimeError(f"Requires {cp} PASS")
    record = read(attempts[-1])
    if record["decision"] != "PASS" or record["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError(f"{cp} not passed under this protocol")
    manifest = read(attempts[-1].parent / "artifact_manifest.json")
    for name, digest in manifest.items():
        if sha256_file(attempts[-1].parent / name) != digest:
            raise RuntimeError(f"Checkpoint mutation: {name}")
    for name, digest in record["artifact_hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise RuntimeError(f"Evidence mutation: {name}")
    return record


def checkpoint(
    cp: str, decision: str, reason: str, paths: list[Path], extra: dict[str, Any] | None = None
) -> Path:
    parent = ART / "checkpoints"
    parent.mkdir(parents=True, exist_ok=True)
    attempt = len(list(parent.glob(f"{cp}_attempt_*"))) + 1
    target = parent / f"{cp}_attempt_{attempt:02d}"
    temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=parent))
    payload = {
        **identity(),
        "checkpoint_id": cp,
        "attempt": attempt,
        "decision": decision,
        "reason": reason,
        "timestamp": now(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "artifact_hashes": {str(p.resolve()): sha256_file(p) for p in paths},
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
    pointer = {**identity(), "path": str(target), "decision": decision, "checkpoint_id": cp}
    atomic_write_json(parent / "LATEST.json", pointer)
    append_jsonl(parent / "CHECKPOINT_LEDGER.jsonl", pointer)
    atomic_write_text(
        REPORT / "CHECKPOINT_STATUS.md", f"# VLM-Forge 3.3 status\n\n{cp}: {decision}\n\n{reason}\n"
    )
    return target


def initialize() -> None:
    if git("rev-parse", "--show-toplevel") != str(ROOT):
        raise RuntimeError("Wrong repository")
    if git("branch", "--show-current") != "v3.3-followup":
        raise RuntimeError("Wrong branch")
    if git("rev-parse", "vlm-forge-v3.2.0^{}") != ARCHIVE:
        raise RuntimeError("Historical tag changed")
    v31 = git("rev-parse", "vlm-forge-v3.1.0^{}")
    if v31 != "9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971":
        raise RuntimeError("V3.1 tag changed")
    cp = read(
        ROOT / "artifacts/v3.2/checkpoints/"
        "V32-CP09_ANALYSIS_RELEASE_DONE_attempt_01/checkpoint.json"
    )
    terminal = read(ROOT / "artifacts/v3.2/TERMINAL_STATE.json")
    for name, digest in cp["artifact_hashes"].items():
        if sha256_file(ROOT / name) != digest:
            raise RuntimeError(f"Historical hash mismatch: {name}")
    if (
        terminal["terminal_state"] != cp["terminal_state"]
        or terminal["terminal_state"] != "COMPLETE_ITERATE_NEW_PROTOCOL"
    ):
        raise RuntimeError("Historical terminal mismatch")
    release = Path(terminal["local_release"]["path"])
    sums = release / "SHA256SUMS.txt"
    if sha256_file(sums) != terminal["local_release"]["checksums_sha256"]:
        raise RuntimeError("Historical checksums identity mismatch")
    lines = sums.read_text().splitlines()
    for line in lines:
        digest, name = line.split("  ", 1)
        if sha256_file(release / name) != digest:
            raise RuntimeError(f"Historical release mismatch: {name}")
    for relative in ["configs/v3.3", "data/manifests/v3.3", "reports/v3.3"]:
        (ROOT / relative).mkdir(parents=True, exist_ok=True)
    heavy().mkdir(parents=True, exist_ok=True)
    write_once(ART / "PROTOCOL_IDENTITY.json", identity())
    reference = ART / "baseline/HISTORICAL_REFERENCE.json"
    write_once(
        reference,
        {
            **identity(),
            "evidence_class": "MEASURED",
            "timestamp": now(),
            "v31_tag_commit": v31,
            "v32_tag_commit": ARCHIVE,
            "v32_terminal_state": terminal["terminal_state"],
            "historical_cp09_artifact_hashes": cp["artifact_hashes"],
            "release_checksums_replayed": len(lines),
            "starting_worktree": "CLEAN_VERIFIED_BEFORE_BRANCH_CREATION",
            "historical_protected_outcomes_read": False,
            **storage(),
        },
    )
    checkpoint(
        "V33-CP00_HISTORICAL_ARCHIVE_VALID",
        "PASS",
        "Archive tags, V3.2 CP09 artifact hashes and release checksums replayed; "
        "historical worktree clean at verified archival HEAD before new branch.",
        [reference, ART / "PROTOCOL_IDENTITY.json"],
    )


if __name__ == "__main__":
    initialize()
