"""Reexecute one frozen candidate in isolated namespaces; never replace labels."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

from vlmforge.io import sha256_file
from vlmforge.v33 import utility
from vlmforge.v33.control import ART, ROOT, heavy, identity, now, read, require, write_once


def main() -> None:
    import torch

    require("V33-CP01")
    if not torch.cuda.is_available() or not os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH"):
        raise RuntimeError("Reviewed GPU wrapper required")
    frame, mapping = utility.frame_and_mapping()
    config = yaml.safe_load((ROOT / "configs/v3.3/development.yaml").read_text())
    base = read(heavy() / "runs/bridge/result.json")
    raw = heavy() / "utility/direct_utility.jsonl"
    original_hash = sha256_file(raw)
    original = json.loads(raw.read_text().splitlines()[0])
    root = heavy() / "engineering/candidate_replay"
    if root.exists():
        raise FileExistsError(root)
    original_heavy = utility.heavy  # type: ignore[attr-defined]
    results: dict[str, Any] = {}
    fields = [
        "scales",
        "kd_loss",
        "kd_gradient_norm",
        "features",
        "teacher_text",
        "teacher_correct_diagnostic",
        "rollout_token_ids",
        "base_adapter_hash",
        "base_state_hash",
        "neighborhood_ids",
        "neighborhood_hash",
    ]
    for threads in [16, 1]:
        torch.set_num_threads(threads)
        namespace = root / f"cpu_threads_{threads}"

        def namespace_root(path: Path = namespace) -> Path:
            return path

        utility.heavy = namespace_root  # type: ignore[attr-defined]
        started = time.perf_counter()
        try:
            utility.measure(frame, mapping[:1], base, config, 1)
        finally:
            utility.heavy = original_heavy  # type: ignore[attr-defined]
        record = json.loads(
            (namespace / "utility/direct_utility.jsonl").read_text().splitlines()[0]
        )
        mismatches = [field for field in fields if record[field] != original[field]]
        results[str(threads)] = {
            "elapsed_seconds": time.perf_counter() - started,
            "measurement_seconds": record["elapsed_seconds"],
            "exact_scientific_fields_equal": not mismatches,
            "mismatched_fields": mismatches,
            "replay_raw_sha256": sha256_file(namespace / "utility/direct_utility.jsonl"),
        }
    if sha256_file(raw) != original_hash:
        raise RuntimeError("Original scientific evidence changed during replay")
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "original_raw_prefix_sha256": original_hash,
        "candidate_id": original["candidate_id"],
        "results": results,
        "original_labels_modified": False,
        "separate_process_candidate_recovery_valid": results["16"]["exact_scientific_fields_equal"],
        "one_cpu_thread_equivalence_valid": results["1"]["exact_scientific_fields_equal"],
        "telemetry": os.environ["VLMFORGE_GPU_TELEMETRY_PATH"],
        "source_sha256": sha256_file(Path(__file__)),
    }
    write_once(ART / "utility/PROCESS_RECOVERY_QUALIFICATION.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
