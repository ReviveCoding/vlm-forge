from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any

from vlmforge.io import atomic_write_text, sha256_file
from vlmforge.v33.control import ART, ROOT, heavy, identity, now, read, write_once


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    quality_root = heavy() / "software_quality"
    directory = quality_root / f"attempt_{len(list(quality_root.glob('attempt_*'))) + 1:02d}"
    directory.mkdir(parents=True)
    environment = dict(os.environ)
    environment.update(
        {
            "VLMFORGE_HEAVY_ROOT": "/home/bjw-0/vlm-forge-heavy",
            "RUFF_CACHE_DIR": str(heavy() / "tool_cache/ruff"),
            "PIP_CACHE_DIR": str(heavy() / "tool_cache/pip"),
            "TMPDIR": str(heavy() / "tool_cache/tmp"),
        }
    )
    Path(environment["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    binary = Path(sys.executable).parent
    checks: dict[str, Any] = {}

    def run(name: str, command: list[str]) -> None:
        started = time.perf_counter()
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        output = directory / f"{name}.log"
        atomic_write_text(output, result.stdout)
        checks[name] = {
            "command": command,
            "exit_status": result.returncode,
            "elapsed_seconds": time.perf_counter() - started,
            "raw_output_path": str(output),
            "raw_output_sha256": sha256_file(output),
        }
        print(f"{name}: " + ("PASS" if result.returncode == 0 else "FAILED"), flush=True)
        if result.returncode:
            write_once(directory / "FAILED.json", {**identity(), "checks": checks})
            raise RuntimeError(f"{name} failed; retained raw output at {output}")

    run("ruff_format", [str(binary / "ruff"), "format", "--check", "src", "tests"])
    run("ruff_check", [str(binary / "ruff"), "check", "src", "tests"])
    run(
        "mypy_strict_v33",
        [
            str(binary / "mypy"),
            "--strict",
            "--follow-imports=silent",
            "--cache-dir",
            str(heavy() / "tool_cache/mypy"),
            "src/vlmforge/v33",
            "tests/v3_3",
        ],
    )
    run(
        "pytest",
        [
            str(binary / "pytest"),
            "-q",
            "--no-cov",
            "-o",
            f"cache_dir={heavy() / 'tool_cache/pytest'}",
        ],
    )
    packages = directory / "packages"
    run("package_build", [sys.executable, "-m", "build", "--outdir", str(packages)])
    wheel = packages / "vlmforge-3.3.0-py3-none-any.whl"
    sdist = packages / "vlmforge-3.3.0.tar.gz"
    forbidden = (".safetensors", ".pt", ".pth", ".parquet", ".arrow", ".duckdb", ".pem", ".key")
    with zipfile.ZipFile(wheel) as wheel_archive:
        wheel_names = wheel_archive.namelist()
    with tarfile.open(sdist) as source_archive:
        sdist_names = source_archive.getnames()
    violations = [
        name
        for name in wheel_names + sdist_names
        if name.endswith(forbidden)
        or "/data/raw/" in name
        or "/data/canonical/" in name
        or "/.env" in name
    ]
    allowed_sdist_roots = {
        "src",
        "tests",
        "README.md",
        "LICENSE",
        "pyproject.toml",
        "PKG-INFO",
        ".gitignore",
    }
    violations += [
        name
        for name in sdist_names
        if len(Path(name).parts) > 1 and Path(name).parts[1] not in allowed_sdist_roots
    ]
    if not any(name.endswith("/licenses/LICENSE") for name in wheel_names):
        violations.append("wheel_license_missing")
    if "vlmforge-3.3.0/LICENSE" not in sdist_names:
        violations.append("sdist_license_missing")
    if violations:
        write_once(
            directory / "FAILED.json",
            {**identity(), "checks": checks, "package_exposure_violations": violations},
        )
        raise RuntimeError(f"Package exposure audit failed: {violations}")
    clean = directory / "clean_install"
    run("clean_venv", [sys.executable, "-m", "venv", str(clean)])
    run(
        "clean_install",
        [str(clean / "bin/python"), "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)],
    )
    # Avoid PYTHONPATH accidentally proving a source-tree import instead of wheel import.
    environment.pop("PYTHONPATH", None)
    run(
        "clean_import",
        [
            str(clean / "bin/python"),
            "-I",
            "-c",
            "import vlmforge; from vlmforge.v33 import control; "
            'assert vlmforge.__version__ == "3.3.0"; '
            'assert "clean_install" in vlmforge.__file__; print(vlmforge.__file__)',
        ],
    )
    cp01 = read(ART / "qualification/attempt_02.json")
    if not all(cp01["checks"].values()):
        raise RuntimeError("CUDA qualification missing")
    versions = {
        str(d.metadata["Name"]): d.version
        for d in importlib.metadata.distributions()
        if d.metadata["Name"]
    }
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "checks": checks,
        "all_required_checks_pass": True,
        "cuda_smoke": "PASS_MEASURED_CP01_AND_DIRECT_UTILITY_CUDA_RUNS",
        "cuda_retrained_by_hosted_ci": False,
        "hosted_ci_executed": False,
        "clean_install_scope": "wheel --no-deps plus isolated stdlib-control-plane import",
        "wheel_sha256": sha256_file(wheel),
        "sdist_sha256": sha256_file(sdist),
        "package_exposure_violations": violations,
        "installed_distribution_versions": versions,
        "whole_pipeline_coverage_claim": False,
    }
    record_name = "SOFTWARE_QUALITY_FINAL.json" if args.final else "SOFTWARE_QUALITY.json"
    write_once(ART / "analysis" / record_name, result)
    print(json.dumps({"status": "PASS", "wheel": str(wheel), "sdist": str(sdist)}, indent=2))


if __name__ == "__main__":
    main()
