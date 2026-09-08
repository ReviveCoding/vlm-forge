"""Append-only GPU phase lifecycle independent of scientific result checkpoints."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from vlmforge.io import sha256_file
from vlmforge.v33.control import heavy, identity, now, storage, write_once
from vlmforge.v33.utility import main


def run() -> None:
    telemetry = os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH")
    if not telemetry:
        raise RuntimeError("GPU phase must use reviewed telemetry wrapper")
    root = heavy() / "phases"
    attempt = root / f"utility_attempt_{len(list(root.glob('utility_attempt_*'))) + 1:02d}"
    attempt.mkdir(parents=True)
    start = time.perf_counter()
    write_once(
        attempt / "START.json",
        {
            **identity(),
            "timestamp": now(),
            "pid": os.getpid(),
            "command": sys.argv,
            "telemetry": telemetry,
            "status": "RUNNING",
            "phase_source_sha256": sha256_file(Path(__file__)),
            **storage(),
        },
    )
    try:
        main()
    except BaseException as error:
        write_once(
            attempt / "END.json",
            {
                **identity(),
                "timestamp": now(),
                "status": "FAILED",
                "exception": type(error).__name__,
                "message": str(error),
                "exit_status": 1,
                "elapsed_seconds": time.perf_counter() - start,
                "telemetry": telemetry,
            },
        )
        raise
    else:
        write_once(
            attempt / "END.json",
            {
                **identity(),
                "timestamp": now(),
                "status": "COMPLETE",
                "exit_status": 0,
                "elapsed_seconds": time.perf_counter() - start,
                "telemetry": telemetry,
                **storage(),
            },
        )


if __name__ == "__main__":
    run()
