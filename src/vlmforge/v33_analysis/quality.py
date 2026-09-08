from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from vlmforge.v33_analysis.constants import ART, HEAVY, ROOT
from vlmforge.v33_analysis.io import identity, now, sha256_file, write_json


def main() -> None:
    directory = HEAVY / "software_quality"
    directory.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update(
        {
            "RUFF_CACHE_DIR": str(HEAVY / "cache/ruff"),
            "MYPY_CACHE_DIR": str(HEAVY / "cache/mypy"),
            "MPLCONFIGDIR": str(HEAVY / "cache/matplotlib"),
            "TMPDIR": str(HEAVY / "tmp"),
        }
    )
    for key in ["MPLCONFIGDIR", "TMPDIR"]:
        Path(environment[key]).mkdir(parents=True, exist_ok=True)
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
        log = directory / f"{name}.log"
        log.write_text(result.stdout)
        checks[name] = {
            "command": command,
            "exit_status": result.returncode,
            "elapsed_seconds": time.perf_counter() - started,
            "log": str(log),
            "log_sha256": sha256_file(log),
        }
        print(f"{name}: {'PASS' if result.returncode == 0 else 'FAILED'}", flush=True)
        if result.returncode:
            raise RuntimeError(f"{name} failed: {log}")

    run(
        "ruff_format",
        [
            str(binary / "ruff"),
            "format",
            "--check",
            "src/vlmforge/v33_analysis",
            "tests/v3_3_analysis_supplement",
        ],
    )
    run(
        "ruff_check",
        [
            str(binary / "ruff"),
            "check",
            "src/vlmforge/v33_analysis",
            "tests/v3_3_analysis_supplement",
        ],
    )
    run(
        "mypy_strict",
        [
            str(binary / "mypy"),
            "--strict",
            "--cache-dir",
            str(HEAVY / "cache/mypy"),
            "src/vlmforge/v33_analysis",
            "tests/v3_3_analysis_supplement",
        ],
    )
    run(
        "pytest",
        [
            str(binary / "pytest"),
            "-q",
            "--no-cov",
            "-o",
            f"cache_dir={HEAVY / 'cache/pytest'}",
            "tests/v3_3_analysis_supplement",
        ],
    )
    run("analysis_replay", [sys.executable, "-m", "vlmforge.v33_analysis.cli", "replay"])
    package = directory / "package"
    run("package_build", [sys.executable, "-m", "build", "--outdir", str(package)])
    wheel = package / "vlmforge-3.3.0-py3-none-any.whl"
    clean = directory / "clean_install"
    run("clean_venv", [sys.executable, "-m", "venv", str(clean)])
    run(
        "clean_install",
        [str(clean / "bin/python"), "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)],
    )
    environment.pop("PYTHONPATH", None)
    run(
        "clean_import",
        [
            str(clean / "bin/python"),
            "-I",
            "-c",
            "import vlmforge.v33_analysis; print(vlmforge.v33_analysis.PROTOCOL_ID)",
        ],
    )
    manifest = json.loads((ART / "SOURCE_EVIDENCE_MANIFEST.json").read_text())
    gpu_log = Path("/home/bjw-0/vlm-forge-heavy/logs/gpu-owner.log")
    if sha256_file(gpu_log) != manifest["gpu_owner_log_sha256_before_supplement_analysis"]:
        raise RuntimeError("GPU owner log changed during CPU-only supplement")
    result = {
        **identity(),
        "timestamp": now(),
        "status": "PASS",
        "checks": checks,
        "all_required_checks_pass": True,
        "tests": checks["pytest"],
        "source_integrity_replay": "PASS",
        "new_gpu_owner_jobs": 0,
        "new_scientific_gpu_work": False,
        "new_model_inference_training_kd_opd": False,
        "package_sha256": sha256_file(wheel),
    }
    write_json(ART / "SOFTWARE_QUALITY.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
