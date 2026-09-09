from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from vlmforge.io import append_jsonl, atomic_write_text, canonical_sha256, sha256_file
from vlmforge.v32.stochastic import (
    STUDENT_PATH,
    _jsd,
    _load_teacher,
    _processor,
    _prompt,
    _rollout,
    _set_seed,
    _trainable_hash,
)
from vlmforge.v32.utility import _answer_inputs, _distribution_features, _ground_truth_loss
from vlmforge.v34.control import (
    ART,
    heavy,
    identity,
    now,
    read,
    require,
    storage,
    verify_context,
    write_once,
)

ETAS = [0.005, 0.01, 0.02, 0.04]
STATE_IDS = ["S1", "S2", "S3"]


def verify_freeze() -> dict[str, Any]:
    freeze = read(ART / "frozen/PREMEASUREMENT_FREEZE.json")
    if freeze["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("Premeasurement freeze protocol mismatch")
    for name, digest in freeze["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise RuntimeError(f"Premeasurement artifact changed: {name}")
    if freeze["etas"] != ETAS or freeze["bridge_states"] != STATE_IDS:
        raise RuntimeError("Frozen states or eta order changed")
    return freeze


def load_data(cohort: str) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    pointer = read(ART / "data/FORGEMM_V34.json")
    directory = Path(pointer["path"])
    if sha256_file(directory / "rows.parquet") != pointer["rows_sha256"]:
        raise RuntimeError("Frozen rows changed")
    frame = pd.read_parquet(directory / "rows.parquet")
    if cohort == "qualification":
        mappings = read(directory / "RECOVERY_NEIGHBORHOODS.json")["mappings"]
    else:
        all_mappings = read(directory / "NEIGHBORHOODS.json")["mappings"]
        mappings = [item for item in all_mappings if item["cohort"] == cohort]
    return frame, mappings


def expected_keys(mappings: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
    return [
        (state_id, str(mapping["candidate_id"]), eta)
        for state_id in STATE_IDS
        for mapping in mappings
        for eta in ETAS
    ]


def read_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def close_stale_phases(phase_root: Path, cohort: str, raw: Path) -> None:
    for phase in sorted(phase_root.glob(f"utility_{cohort}_attempt_*")):
        terminal = [phase / name for name in ("END.json", "FAILURE.json", "INTERRUPTED.json")]
        if (phase / "START.json").exists() and not any(path.exists() for path in terminal):
            write_once(
                phase / "INTERRUPTED.json",
                {
                    **identity(),
                    "timestamp": now(),
                    "status": "INTERRUPTED",
                    "reason": "reconciled_by_subsequent_exclusive_gpu_wrapper_invocation",
                    "transactions_total": len(read_records(raw)),
                    "protected_data_accessed": False,
                },
            )


def validate_prefix(
    records: list[dict[str, Any]],
    mappings: list[dict[str, Any]],
    cohort: str,
) -> None:
    keys = expected_keys(mappings)
    if len(records) > len(keys):
        raise RuntimeError("Utility transaction prefix is longer than the frozen plan")
    prior = "GENESIS"
    bridge = read(ART / "bridge/BRIDGE_STATES.json")
    adapter_hashes = {item["state_id"]: item["adapter_hash"] for item in bridge["states"]}
    mapping_hashes = {
        str(item["candidate_id"]): str(item["h_local_hash"]) for item in mappings
    }
    for index, record in enumerate(records):
        state_id, candidate_id, eta = keys[index]
        payload = {key: value for key, value in record.items() if key != "record_hash"}
        if (
            record["protocol_id"] != identity()["protocol_id"]
            or record["cohort"] != cohort
            or record["state_id"] != state_id
            or record["candidate_id"] != candidate_id
            or float(record["eta_requested"]) != eta
            or record["base_adapter_hash"] != adapter_hashes[state_id]
            or record["h_local_hash"] != mapping_hashes[candidate_id]
            or record["previous_record_hash"] != prior
            or canonical_sha256(payload) != record["record_hash"]
        ):
            raise RuntimeError(f"Utility prefix replay failed at transaction {index}")
        prior = record["record_hash"]


def neighbor_losses(
    model: Any,
    processor: Any,
    indexed: pd.DataFrame,
    neighbor_ids: list[str],
) -> list[float]:
    values: list[float] = []
    with torch.no_grad():
        for example_id in neighbor_ids:
            inputs, answer, prompt_length = _answer_inputs(
                processor, indexed.loc[example_id]
            )
            loss = _ground_truth_loss(model, inputs, answer, prompt_length)
            values.append(float(loss.detach()))
            del inputs, answer, loss
    return values


def gradient_norm(parameters: list[Any]) -> float:
    squared = torch.zeros((), device="cuda:0", dtype=torch.float64)
    for parameter in parameters:
        if parameter.grad is not None:
            squared += parameter.grad.detach().double().square().sum()
    return float(squared.sqrt())


def achieved_norm(parameters: list[Any], base: list[Any]) -> float:
    squared = torch.zeros((), device="cuda:0", dtype=torch.float64)
    for parameter, original in zip(parameters, base, strict=True):
        squared += (parameter.detach().double() - original.double()).square().sum()
    return float(squared.sqrt())


def restore(parameters: list[Any], base: list[Any]) -> None:
    with torch.no_grad():
        for parameter, original in zip(parameters, base, strict=True):
            parameter.copy_(original)


def measure_candidate(
    model: Any,
    teacher: Any,
    processor: Any,
    indexed: pd.DataFrame,
    row: Any,
    mapping: dict[str, Any],
    state_id: str,
    state_result: dict[str, Any],
    cohort: str,
    raw: Path,
    records: list[dict[str, Any]],
    remaining_etas: list[float],
) -> int:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    base = [parameter.detach().clone() for parameter in parameters]
    base_hash = _trainable_hash(model)
    if base_hash != state_result["final_trainable_hash"]:
        raise RuntimeError(f"Source adapter hash mismatch before candidate: {state_id}")
    for parameter in parameters:
        parameter.grad = None
    inputs = _prompt(processor, row)
    completion, full = _rollout(model, inputs, 16)
    prompt_length = int(full["input_ids"].shape[1] - completion.shape[1])
    model.train()
    model.config.use_cache = False
    student_output = model(**full, use_cache=False)
    with torch.no_grad():
        teacher_output = teacher(**full, use_cache=False)
    student_logits = student_output.logits[:, prompt_length - 1 : -1, :].float()
    teacher_logits = teacher_output.logits[:, prompt_length - 1 : -1, :].float()
    if (
        student_logits.shape != teacher_logits.shape
        or student_logits.shape[1] != completion.shape[1]
    ):
        raise RuntimeError("Scientific token-state alignment failure")
    features = _distribution_features(student_logits, teacher_logits)
    kd_loss = _jsd(student_logits, teacher_logits, 0.5)
    kd_loss.backward()
    grad_norm = gradient_norm(parameters)
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise RuntimeError(f"Invalid KD gradient norm: {state_id}/{row.example_id}")
    logits_dir = raw.parent / "logits" / state_id
    logits_dir.mkdir(parents=True, exist_ok=True)
    logits_path = logits_dir / f"{row.example_id}.pt"
    if not logits_path.exists():
        torch.save(
            {
                "student_logits": student_logits.detach().to(torch.bfloat16).cpu(),
                "teacher_logits": teacher_logits.detach().to(torch.bfloat16).cpu(),
                "completion_token_ids": completion.detach().cpu(),
                "prompt_length": prompt_length,
            },
            logits_path,
        )
    logits_hash = sha256_file(logits_path)
    del student_output, teacher_output, student_logits, teacher_logits
    gc.collect()
    neighbor_ids = [str(value) for value in mapping["h_local_ids"]]
    pre = neighbor_losses(model, processor, indexed, neighbor_ids)
    committed = 0
    for eta in remaining_etas:
        restore(parameters, base)
        with torch.no_grad():
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.add_(parameter.grad, alpha=-eta / grad_norm)
        achieved = achieved_norm(parameters, base)
        relative_error = abs(achieved - eta) / eta
        if relative_error > 0.01:
            raise RuntimeError(
                f"Achieved update norm outside tolerance: {state_id}/{row.example_id}/{eta}"
            )
        perturbed_hash = _trainable_hash(model)
        post = neighbor_losses(model, processor, indexed, neighbor_ids)
        pairs = [
            {
                "neighbor_id": neighbor_id,
                "pre_loss": before,
                "post_loss": after,
                "improvement": before - after,
            }
            for neighbor_id, before, after in zip(neighbor_ids, pre, post, strict=True)
        ]
        utility = sum(item["improvement"] for item in pairs) / len(pairs)
        restore(parameters, base)
        restoration_hash = _trainable_hash(model)
        if restoration_hash != base_hash or perturbed_hash == base_hash:
            raise RuntimeError("Scientific perturbation/restoration identity failure")
        payload = {
            **identity(),
            "evidence_class": "MEASURED",
            "cohort": cohort,
            "candidate_id": str(row.example_id),
            "task_family": str(row.task_family),
            "difficulty": str(row.difficulty),
            "state_id": state_id,
            "base_adapter_hash": state_result["adapter_hash"],
            "base_trainable_hash": base_hash,
            "eta_requested": eta,
            "eta_achieved": achieved,
            "eta_relative_error": relative_error,
            "normalization": "global_trainable_adapter_update_l2",
            "kd_loss": float(kd_loss.detach()),
            "gradient_norm": grad_norm,
            "completion_length": int(completion.shape[1]),
            "completion_token_ids": completion.detach().cpu().tolist()[0],
            **features,
            "h_local_ids": neighbor_ids,
            "h_local_hash": mapping["h_local_hash"],
            "h_local_same_task_count": 8,
            "h_local_cross_task_fallback": False,
            "pair_losses": pairs,
            "utility_local": utility,
            "perturbed_trainable_hash": perturbed_hash,
            "restoration_trainable_hash": restoration_hash,
            "restoration_exact": True,
            "logits_path": str(logits_path),
            "logits_sha256": logits_hash,
            "timestamp": now(),
            "protected_data_accessed": False,
            "previous_record_hash": records[-1]["record_hash"] if records else "GENESIS",
        }
        payload["record_hash"] = canonical_sha256(payload)
        append_jsonl(raw, payload)
        records.append(payload)
        committed += 1
        print(
            f"{cohort} transactions={len(records)} "
            f"{state_id} {row.example_id} eta={eta}",
            flush=True,
        )
    restore(parameters, base)
    for parameter in parameters:
        parameter.grad = None
    del inputs, completion, full, kd_loss, parameters, base
    gc.collect()
    torch.cuda.empty_cache()
    return committed


def run(cohort: str, max_transactions: int | None) -> None:
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    verify_context()
    require("V34-CP02_DATA_STATE_NEIGHBORHOOD_FROZEN")
    verify_freeze()
    telemetry = os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH")
    if not telemetry or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Utility measurement requires the reviewed single-GPU wrapper")
    frame, mappings = load_data(cohort)
    indexed = frame.set_index("example_id", drop=False)
    evidence = heavy() / "evidence" / cohort
    evidence.mkdir(parents=True, exist_ok=True)
    raw = evidence / "transactions.jsonl"
    records = read_records(raw)
    validate_prefix(records, mappings, cohort)
    planned = expected_keys(mappings)
    if len(records) == len(planned):
        print(json.dumps({"status": "ALREADY_COMPLETE", "transactions": len(records)}))
        return
    phase_root = heavy() / "phases"
    close_stale_phases(phase_root, cohort, raw)
    phase = phase_root / (
        f"utility_{cohort}_attempt_"
        f"{len(list(phase_root.glob(f'utility_{cohort}_attempt_*'))) + 1:02d}"
    )
    phase.mkdir(parents=True)
    source_snapshot = phase / "EXECUTED_SOURCE.py"
    atomic_write_text(source_snapshot, Path(__file__).read_text())
    write_once(
        phase / "START.json",
        {
            **identity(),
            "timestamp": now(),
            "status": "RUNNING",
            "command": sys.argv,
            "cohort": cohort,
            "planned_transactions": len(planned),
            "validated_prefix_transactions": len(records),
            "max_new_transactions": max_transactions,
            "telemetry": telemetry,
            "source_sha256": sha256_file(Path(__file__)),
            "source_snapshot": str(source_snapshot),
            **storage(),
        },
    )
    started = time.perf_counter()
    _set_seed({"qualification": 34003, "development": 34004, "sealed_replication": 34005}[cohort])
    teacher = _load_teacher()
    processor = _processor(50176)
    bridge = read(ART / "bridge/BRIDGE_STATES.json")
    state_results = {item["state_id"]: item for item in bridge["states"]}
    new_count = 0
    try:
        for state_id in STATE_IDS:
            if max_transactions is not None and new_count >= max_transactions:
                break
            state_result = state_results[state_id]
            base: Any = AutoModelForImageTextToText.from_pretrained(
                STUDENT_PATH,
                dtype=torch.bfloat16,
                device_map={"": 0},
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            model: Any = PeftModel.from_pretrained(
                base, state_result["adapter_path"], is_trainable=True
            )
            model.eval()
            for mapping in mappings:
                if max_transactions is not None and new_count >= max_transactions:
                    break
                candidate_id = str(mapping["candidate_id"])
                completed = {
                    float(record["eta_requested"])
                    for record in records
                    if record["state_id"] == state_id
                    and record["candidate_id"] == candidate_id
                }
                remaining = [eta for eta in ETAS if eta not in completed]
                if not remaining:
                    continue
                if max_transactions is not None:
                    remaining = remaining[: max_transactions - new_count]
                new_count += measure_candidate(
                    model,
                    teacher,
                    processor,
                    indexed,
                    indexed.loc[candidate_id],
                    mapping,
                    state_id,
                    state_result,
                    cohort,
                    raw,
                    records,
                    remaining,
                )
            del model, base
            gc.collect()
            torch.cuda.empty_cache()
        validate_prefix(records, mappings, cohort)
        status = "COMPLETE" if len(records) == len(planned) else "PARTIAL_COMPLETE"
        write_once(
            phase / "END.json",
            {
                **identity(),
                "timestamp": now(),
                "status": status,
                "exit_status": 0,
                "cohort": cohort,
                "transactions_total": len(records),
                "transactions_new": new_count,
                "planned_transactions": len(planned),
                "raw_sha256": sha256_file(raw),
                "telemetry": telemetry,
                "elapsed_seconds": time.perf_counter() - started,
                **storage(),
            },
        )
    except BaseException as error:
        write_once(
            phase / "FAILURE.json",
            {
                **identity(),
                "timestamp": now(),
                "status": "FAILED",
                "exception": type(error).__name__,
                "message": str(error),
                "transactions_total": len(read_records(raw)),
                "telemetry": telemetry,
            },
        )
        raise
    finally:
        del teacher
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cohort",
        choices=["qualification", "development", "sealed_replication"],
        required=True,
    )
    parser.add_argument("--max-transactions", type=int)
    args = parser.parse_args()
    run(args.cohort, args.max_transactions)


if __name__ == "__main__":
    main()
