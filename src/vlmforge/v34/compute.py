from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from vlmforge.io import sha256_file
from vlmforge.v34.control import heavy, read


def telemetry_summary(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path, skipinitialspace=True)
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "samples": len(frame),
        "peak_memory_mib": int(frame.memory_used_mib.max()),
        "maximum_temperature_c": float(frame.temperature_c.max()),
        "mean_gpu_utilization_percent": float(frame.utilization_gpu_percent.mean()),
        "maximum_gpu_utilization_percent": float(frame.utilization_gpu_percent.max()),
    }


def phase_records() -> list[dict[str, Any]]:
    records = []
    for start_path in sorted(heavy().rglob("START.json")):
        start = read(start_path)
        terminals = [
            start_path.parent / name
            for name in ("END.json", "FAILURE.json", "INTERRUPTED.json")
            if (start_path.parent / name).exists()
        ]
        if len(terminals) != 1:
            raise RuntimeError(f"Phase terminal-record failure: {start_path.parent}")
        terminal = read(terminals[0])
        telemetry = telemetry_summary(Path(start["telemetry"]))
        records.append(
            {
                "phase": start_path.parent.name,
                "command": start["command"],
                "started_at": start["timestamp"],
                "ended_at": terminal["timestamp"],
                "status": terminal["status"],
                "exit_status": terminal.get("exit_status"),
                "elapsed_seconds": terminal.get("elapsed_seconds"),
                "start_sha256": sha256_file(start_path),
                "terminal_path": str(terminals[0]),
                "terminal_sha256": sha256_file(terminals[0]),
                "telemetry": telemetry,
            }
        )
    return records


def compute_summary() -> dict[str, Any]:
    records = phase_records()
    return {
        "phases": records,
        "phase_count": len(records),
        "recorded_phase_gpu_hours": sum(
            float(item["elapsed_seconds"] or 0.0) for item in records
        )
        / 3600,
        "all_phases_terminal": True,
        "all_success_or_explicitly_preserved": all(
            item["status"]
            in {"PASS", "COMPLETE", "PARTIAL_COMPLETE", "INTERRUPTED", "FAILED"}
            for item in records
        ),
        "accounting_scope": (
            "exclusive-wrapper wall phases including model loading, host overhead, and GPU "
            "work; not utilization-integrated execution time"
        ),
    }
