from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vlmforge.io import atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root

PACKAGES = [
    "torch",
    "torchvision",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "datasets",
    "bitsandbytes",
    "duckdb",
    "pyarrow",
    "numpy",
    "pandas",
    "scikit-learn",
]


def capture(output: Path) -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    freeze = sorted(
        f"{dist.metadata['Name']}=={dist.version}"
        for dist in importlib.metadata.distributions()
        if dist.metadata["Name"]
    )
    cuda_path = repo_root() / "artifacts/environment/cuda_qualification.json"
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": versions,
        "installed_distributions": freeze,
        "cuda_qualification_sha256": sha256_file(cuda_path),
        "repo": str(repo_root()),
        "heavy_root": str(heavy_root()),
    }
    payload["environment_hash"] = canonical_sha256(payload)
    atomic_write_json(output, payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(capture(args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
