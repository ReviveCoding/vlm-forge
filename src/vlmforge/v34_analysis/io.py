from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vlmforge.v34_analysis.constants import ART, BRANCH, HEAVY, ROOT


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(json_safe(value), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_table(frame: pd.DataFrame, name: str, heavy: bool = False) -> Path:
    target = (HEAVY / "tables" if heavy else ART / "tables") / f"{name}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)
    if not heavy:
        frame.to_csv(target.with_suffix(".csv"), index=False)
    return target


def checkpoint(checkpoint_id: str, status: str, outputs: list[Path], detail: Any) -> Path:
    target = ART / "checkpoints" / f"{checkpoint_id}.json"
    payload = {
        "branch": BRANCH,
        "checkpoint": checkpoint_id,
        "detail": detail,
        "evidence_class": "POSTHOC_DERIVED",
        "git_head_at_checkpoint": git("rev-parse", "HEAD"),
        "outputs": {str(path): sha256_file(path) for path in outputs if path.exists()},
        "protected_or_public_access": False,
        "scientific_gpu_work": False,
        "status": status,
        "timestamp": now(),
    }
    atomic_json(target, payload)
    return target


def require_branch() -> None:
    if git("rev-parse", "--show-toplevel") != str(ROOT):
        raise RuntimeError("Wrong repository")
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("Wrong supplement branch")
