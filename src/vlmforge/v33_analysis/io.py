from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.v33_analysis.constants import (
    ART,
    HEAVY,
    PROTOCOL_ID,
    REPORT,
    ROOT,
    SOURCE_COMMIT,
    TABLES,
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def json_safe(value: Any) -> Any:
    """Recursively encode undefined floating diagnostics as explicit JSON null."""
    if value.__class__.__module__.startswith("numpy") and hasattr(value, "item"):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def identity(evidence_class: str = "POSTHOC_DERIVED") -> dict[str, Any]:
    return {
        "supplement_protocol_id": PROTOCOL_ID,
        "source_v33_commit": SOURCE_COMMIT,
        "evidence_class": evidence_class,
        "source_manifest": "artifacts/v3.3-analysis-supplement/SOURCE_EVIDENCE_MANIFEST.json",
    }


def checkpoint(name: str, requirements: dict[str, Any], artifacts: list[Path]) -> Path:
    if not all(bool(v) for v in requirements.values()):
        raise RuntimeError(f"Checkpoint {name} failed: {requirements}")
    directory = ART / "checkpoints" / f"{name}_attempt_01"
    if directory.exists():
        raise FileExistsError(directory)
    record = {
        **identity(),
        "checkpoint": name,
        "decision": "PASS",
        "timestamp": now(),
        "requirements": requirements,
        "artifact_hashes": {str(p.relative_to(ROOT)): sha256_file(p) for p in artifacts},
    }
    write_json(directory / "checkpoint.json", record)
    write_json(
        directory / "artifact_manifest.json",
        {"checkpoint.json": sha256_file(directory / "checkpoint.json")},
    )
    write_json(ART / "checkpoints/LATEST.json", record)
    return directory / "checkpoint.json"


def ensure_roots() -> None:
    for path in [ART, HEAVY, HEAVY / "canonical", HEAVY / "tables", REPORT, TABLES]:
        path.mkdir(parents=True, exist_ok=True)
