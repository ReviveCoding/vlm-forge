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

ALLOWED = ["src", "configs", "research", "reports", "artifacts/checkpoints"]
DENIED = [
    "**/model*.safetensors",
    "**/adapter_model*.safetensors",
    "**/raw/**",
    "**/*token*",
    "**/*credential*",
]


def build() -> dict[str, Any]:
    root = repo_root()
    protocol = json.loads(
        (root / "artifacts/frozen/FREEZE_MANIFEST.json").read_text(encoding="utf-8")
    )["protocol_id"]
    release_root = heavy_root() / "releases"
    release_root.mkdir(parents=True, exist_ok=True)
    base_name = f"vlmforge-3.1.0-{protocol[:8]}"
    target = release_root / base_name
    if target.exists():
        attempts = list(release_root.glob(f"{base_name}-attempt*"))
        target = release_root / f"{base_name}-attempt{len(attempts) + 2:02d}"
    temporary = Path(tempfile.mkdtemp(prefix=".vlmforge-release-", dir=release_root))
    try:
        for relative in ALLOWED:
            source = root / relative
            destination = temporary / relative
            if source.is_dir():
                shutil.copytree(
                    source,
                    destination,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".coverage"),
                )
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        files = sorted(path for path in temporary.rglob("*") if path.is_file())
        violations = [
            str(path.relative_to(temporary))
            for path in files
            if any(
                fnmatch.fnmatch(str(path.relative_to(temporary)).lower(), pattern.lower())
                for pattern in DENIED
            )
        ]
        if violations:
            raise RuntimeError(f"Release deny-pattern violations: {violations}")
        records: dict[str, dict[str, Any]] = {
            str(path.relative_to(temporary)): {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in files
        }
        manifest = {
            "project": "VLM-Forge 3.1",
            "version": "3.1.0",
            "protocol_id": protocol,
            "terminal_scientific_decision": "RETAIN_BASELINE",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_allowlist": ALLOWED,
            "deny_patterns": DENIED,
            "files": records,
            "payload_identity": canonical_sha256(records),
            "total_bytes": sum(record["bytes"] for record in records.values()),
            "contains_model_or_adapter_weights": False,
            "contains_raw_datasets_or_predictions": False,
            "remote_publication": False,
        }
        atomic_write_json(temporary / "RELEASE_MANIFEST.json", manifest)
        records["RELEASE_MANIFEST.json"] = {
            "bytes": (temporary / "RELEASE_MANIFEST.json").stat().st_size,
            "sha256": sha256_file(temporary / "RELEASE_MANIFEST.json"),
        }
        checksums = "".join(
            f"{record['sha256']}  {relative}\n" for relative, record in sorted(records.items())
        )
        atomic_write_text(temporary / "SHA256SUMS.txt", checksums)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    result = {
        "evidence_class": "MEASURED",
        "path": str(target),
        "protocol_id": protocol,
        "files": len(records) + 1,
        "bytes": sum(record["bytes"] for record in records.values())
        + (target / "SHA256SUMS.txt").stat().st_size,
        "manifest_sha256": sha256_file(target / "RELEASE_MANIFEST.json"),
        "checksums_sha256": sha256_file(target / "SHA256SUMS.txt"),
        "deny_pattern_violations": [],
        "local_only": True,
    }
    atomic_write_json(root / "artifacts/release/LOCAL_RELEASE.json", result)
    return result


def main() -> int:
    print(json.dumps(build(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
