from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from typing import Any, cast

from filelock import FileLock, Timeout

from vlmforge.checkpoints import protocol_identity, validate_latest
from vlmforge.io import append_jsonl, atomic_write_json
from vlmforge.paths import repo_root

PHASES = [
    ("CP00", "environment"),
    ("CP01", "backend"),
    ("CP02", "data"),
    ("CP03", "opd_health"),
    ("CP04", "method"),
    ("CP05", "freeze"),
    ("CP06", "confirmatory"),
    ("CP07", "protected"),
    ("CP08", "analysis"),
    ("CP09", "release"),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def initial_state() -> dict[str, Any]:
    proto = protocol_identity()
    return {
        "schema_version": 1,
        "project": "VLM-Forge 3.1",
        "protocol_id": proto["protocol_id"],
        "status": "ACTIVE",
        "current_phase": "CP00",
        "started_at": now(),
        "phases": {cp: {"status": "PENDING", "name": name} for cp, name in PHASES},
        "updated_at": now(),
    }


def ensure_controller() -> dict[str, Any]:
    root = repo_root()
    directory = root / "artifacts/controller"
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "STATE.json"
    proto = protocol_identity()
    atomic_write_json(directory / "PROTOCOL_IDENTITY.json", proto)
    for name in [
        "PHASE_LEDGER.jsonl",
        "FAILURE_LEDGER.jsonl",
        "COMMAND_LEDGER.jsonl",
        "RESOURCE_LEDGER.jsonl",
    ]:
        (directory / name).touch(exist_ok=True)
    if not state_path.exists():
        state = initial_state()
        atomic_write_json(state_path, state)
        append_jsonl(
            directory / "PHASE_LEDGER.jsonl",
            {
                "event": "CONTROLLER_INITIALIZED",
                "timestamp": now(),
                "protocol_id": proto["protocol_id"],
            },
        )
        return state
    state = cast(dict[str, Any], json.loads(state_path.read_text(encoding="utf-8")))
    if state["protocol_id"] != proto["protocol_id"]:
        raise RuntimeError(
            "Protocol identity changed; close or migrate the existing protocol explicitly"
        )
    return state


def mark_checkpoint_pass(checkpoint_id: str) -> None:
    root = repo_root()
    state_path = root / "artifacts/controller/STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["phases"][checkpoint_id]["status"] = "PASS"
    state["current_phase"] = next(
        (cp for cp, _ in PHASES if state["phases"][cp]["status"] != "PASS"), None
    )
    state["updated_at"] = now()
    atomic_write_json(state_path, state)
    append_jsonl(
        root / "artifacts/controller/PHASE_LEDGER.jsonl",
        {"event": "CHECKPOINT_PASS", "checkpoint_id": checkpoint_id, "timestamp": now()},
    )


def migrate_protocol(reason: str) -> tuple[str, str]:
    root = repo_root()
    state_path = root / "artifacts/controller/STATE.json"
    state = cast(dict[str, Any], json.loads(state_path.read_text(encoding="utf-8")))
    if state["phases"]["CP05"]["status"] == "PASS":
        raise RuntimeError("Protocol migration is forbidden after CP05; create a new protocol")
    old_id = str(state["protocol_id"])
    new_id = protocol_identity()["protocol_id"]
    if old_id == new_id:
        return old_id, new_id
    for checkpoint_id, _ in PHASES:
        state["phases"][checkpoint_id]["status"] = "PENDING"
    state["protocol_id"] = new_id
    state["current_phase"] = "CP00"
    state["status"] = "ACTIVE"
    state["updated_at"] = now()
    atomic_write_json(state_path, state)
    append_jsonl(
        root / "artifacts/controller/FAILURE_LEDGER.jsonl",
        {
            "event": "PROTOCOL_IDENTITY_MIGRATION",
            "old_protocol_id": old_id,
            "new_protocol_id": new_id,
            "reason": reason,
            "prior_checkpoint_retained": True,
            "timestamp": now(),
        },
    )
    return old_id, new_id


def run_all(resume: bool) -> int:
    root = repo_root()
    lock = FileLock(str(root / "artifacts/controller/controller.lock"), timeout=0)
    try:
        with lock:
            state = ensure_controller()
            valid, errors = validate_latest()
            latest_exists = (root / "artifacts/checkpoints/LATEST.json").exists()
            if resume and latest_exists and not valid:
                state["status"] = "INVALID_CHECKPOINT_REQUIRES_AUDIT"
                state["updated_at"] = now()
                atomic_write_json(root / "artifacts/controller/STATE.json", state)
                append_jsonl(
                    root / "artifacts/controller/FAILURE_LEDGER.jsonl",
                    {"event": "CHECKPOINT_HASH_FAILURE", "errors": errors, "timestamp": now()},
                )
                return 2
            current = next(
                (cp for cp, _ in PHASES if state["phases"][cp]["status"] != "PASS"), None
            )
            state["current_phase"] = current
            state["updated_at"] = now()
            atomic_write_json(root / "artifacts/controller/STATE.json", state)
            print(
                json.dumps(
                    {
                        "status": state["status"],
                        "first_incomplete_phase": current,
                        "resume": resume,
                    },
                    indent=2,
                )
            )
            return 0
    except Timeout:
        print("Controller already owns the phase lock")
        return 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vlmforge.controller")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run-all")
    run.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run-all":
        return run_all(args.resume)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
