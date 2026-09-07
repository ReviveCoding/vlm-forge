from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from vlmforge.io import canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root

IDENTITY_FILES = (
    "VLMFORGE_CODEX_MASTER_V3_2.md",
    "research/v3.2/protocol.yaml",
    "research/v3.2/EVAL_CONTRACT.yaml",
    "research/v3.2/eval_fixtures.json",
)


def identity() -> dict[str, Any]:
    root = repo_root()
    hashes = {relative: sha256_file(root / relative) for relative in IDENTITY_FILES}
    return {
        "schema_version": 1,
        "project": "VLM-Forge 3.2",
        "protocol_id": canonical_sha256(hashes),
        "identity_files": hashes,
        "v3_1_protocol_id": "cde8636f132443086eb856ccb29a791a7cd0db30f997d97cee11337af2d4c52e",
        "v3_1_archive_commit": "9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971",
        "v3_1_archive_tag": "vlm-forge-v3.1.0",
    }


def protocol_id() -> str:
    return str(identity()["protocol_id"])


def repository_root() -> Path:
    return repo_root() / "artifacts/v3.2"


def evidence_root() -> Path:
    return heavy_root() / "v3.2/evidence" / protocol_id()


def load_record(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))
