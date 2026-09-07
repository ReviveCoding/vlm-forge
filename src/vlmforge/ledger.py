from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from typing import Any

from vlmforge.io import append_jsonl
from vlmforge.paths import heavy_root, repo_root


def record_command(phase: str, command: str, status: str, evidence: str | None) -> None:
    append_jsonl(
        repo_root() / "artifacts/controller/COMMAND_LEDGER.jsonl",
        {
            "phase": phase,
            "command": command,
            "status": status,
            "evidence": evidence,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def record_resources(phase: str) -> dict[str, Any]:
    root = repo_root()
    heavy = heavy_root()
    payload = {
        "phase": phase,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "windows_free_gib": round(shutil.disk_usage(root).free / 1024**3, 3),
        "heavy_free_gib": round(shutil.disk_usage(heavy).free / 1024**3, 3),
    }
    append_jsonl(root / "artifacts/controller/RESOURCE_LEDGER.jsonl", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    command_parser = sub.add_parser("command")
    command_parser.add_argument("--phase", required=True)
    command_parser.add_argument("--identity", required=True)
    command_parser.add_argument("--status", required=True)
    command_parser.add_argument("--evidence")
    resource_parser = sub.add_parser("resources")
    resource_parser.add_argument("--phase", required=True)
    args = parser.parse_args(argv)
    if args.command == "command":
        record_command(args.phase, args.identity, args.status, args.evidence)
    else:
        print(json.dumps(record_resources(args.phase), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
