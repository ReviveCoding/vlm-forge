from __future__ import annotations

import fnmatch
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.io import atomic_write_json, atomic_write_text, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.v32.identity import identity

ALLOWED = [
    "AGENTS.md",
    "VLMFORGE_CODEX_MASTER_V3_2.md",
    "README.md",
    "pyproject.toml",
    "src/vlmforge/v32",
    "configs/v3.2",
    "research/v3.2",
    "reports/v3.2",
    "artifacts/v3.2",
    "data/manifests/v3.2",
    "tests/v3_2",
]
DENIED = [
    "**/*.safetensors",
    "**/*.bin",
    "**/*.pt",
    "**/*.pth",
    "**/*.parquet",
    "**/*.arrow",
    "**/*.duckdb",
    "**/*.png",
    "**/*.jpg",
    "**/*.jpeg",
    "**/*.zip",
    "**/*.tar",
    "**/*.gz",
    "**/.env*",
    "**/*credential*",
    "**/__pycache__/**",
    "**/*.pyc",
]
CONTENT_DENY = [
    "BEGIN " + "OPENSSH PRIVATE KEY",
    "BEGIN " + "RSA PRIVATE KEY",
    "AWS_SECRET" + "_ACCESS_KEY=",
]
MAX_FILE_BYTES = 5 * 1024 * 1024


def _denied(relative: str) -> bool:
    lowered = relative.lower()
    return any(fnmatch.fnmatch(lowered, pattern.lower()) for pattern in DENIED)


def build() -> dict[str, Any]:
    root = repo_root()
    protocol_id = identity()["protocol_id"]
    release_root = heavy_root() / "releases"
    release_root.mkdir(parents=True, exist_ok=True)
    base_name = f"vlmforge-3.2.0-{protocol_id[:8]}-negative"
    attempts = sorted(release_root.glob(f"{base_name}-attempt*"))
    target = release_root / f"{base_name}-attempt{len(attempts) + 1:02d}"
    temporary = Path(tempfile.mkdtemp(prefix=f".{base_name}-", dir=release_root))
    try:
        for relative in ALLOWED:
            source = root / relative
            if not source.exists():
                continue
            destination = temporary / relative
            if source.is_dir():
                ignored_names = ["__pycache__", "*.pyc", ".coverage"]
                if relative == "artifacts/v3.2":
                    ignored_names.append("release")
                shutil.copytree(
                    source,
                    destination,
                    ignore=shutil.ignore_patterns(*ignored_names),
                )
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        files = sorted(path for path in temporary.rglob("*") if path.is_file())
        violations: list[str] = []
        for path in files:
            relative = str(path.relative_to(temporary))
            if _denied(relative) or path.stat().st_size > MAX_FILE_BYTES:
                violations.append(relative)
                continue
            if path.suffix.lower() in {".md", ".txt", ".json", ".yaml", ".yml", ".py", ".toml"}:
                text = path.read_text(encoding="utf-8", errors="replace")
                if any(marker in text for marker in CONTENT_DENY):
                    violations.append(relative)
        if violations:
            raise RuntimeError(f"Release audit violations: {sorted(violations)}")
        records: dict[str, dict[str, Any]] = {
            str(path.relative_to(temporary)): {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in files
        }
        manifest = {
            "schema_version": 1,
            "project": "VLM-Forge 3.2",
            "version": "3.2.0",
            "protocol_id": protocol_id,
            "terminal_scientific_state": "COMPLETE_ITERATE_NEW_PROTOCOL",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_allowlist": ALLOWED,
            "deny_patterns": DENIED,
            "maximum_file_bytes": MAX_FILE_BYTES,
            "files": records,
            "payload_identity": canonical_sha256(records),
            "total_bytes": sum(record["bytes"] for record in records.values()),
            "contains_model_or_adapter_weights": False,
            "contains_raw_or_protected_datasets": False,
            "contains_raw_model_predictions": False,
            "remote_publication": False,
        }
        atomic_write_json(temporary / "RELEASE_MANIFEST.json", manifest)
        checksums = {
            str(path.relative_to(temporary)): sha256_file(path)
            for path in sorted(temporary.rglob("*"))
            if path.is_file()
        }
        atomic_write_text(
            temporary / "SHA256SUMS.txt",
            "".join(f"{digest}  {relative}\n" for relative, digest in checksums.items()),
        )
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    result = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "path": str(target),
        "protocol_id": protocol_id,
        "files": len(records) + 2,
        "bytes": sum(path.stat().st_size for path in target.rglob("*") if path.is_file()),
        "manifest_sha256": sha256_file(target / "RELEASE_MANIFEST.json"),
        "checksums_sha256": sha256_file(target / "SHA256SUMS.txt"),
        "audit_violations": [],
        "local_only": True,
    }
    output = root / "artifacts/v3.2/release/LOCAL_RELEASE.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output, result)
    return result


def main() -> int:
    print(json.dumps(build(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
