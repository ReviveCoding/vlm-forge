from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.io import atomic_write_json, canonical_sha256, sha256_file


def manifest(directory: Path, output: Path) -> dict[str, Any]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and "/.cache/" not in str(path):
            records[str(path.relative_to(directory))] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    payload = {
        "evidence_class": "MEASURED",
        "directory": str(directory),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "files": records,
        "total_bytes": sum(record["bytes"] for record in records.values()),
    }
    payload["manifest_hash"] = canonical_sha256(payload)
    atomic_write_json(output, payload)
    return payload


def verify(manifest_path: Path) -> dict[str, Any]:
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    directory = Path(source["directory"])
    errors: list[dict[str, str]] = []
    for relative, expected in source["files"].items():
        path = directory / relative
        if not path.is_file():
            errors.append({"path": relative, "error": "missing"})
        elif path.stat().st_size != expected["bytes"]:
            errors.append({"path": relative, "error": "size_mismatch"})
        elif sha256_file(path) != expected["sha256"]:
            errors.append({"path": relative, "error": "sha256_mismatch"})
    return {
        "evidence_class": "MEASURED",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "valid": not errors,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify:
        print(json.dumps(verify(args.verify), indent=2))
    elif args.directory and args.output:
        print(json.dumps(manifest(args.directory, args.output), indent=2))
    else:
        parser.error("provide --verify or both --directory and --output")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
