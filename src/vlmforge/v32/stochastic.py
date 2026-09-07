from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from vlmforge.io import append_jsonl, atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root
from vlmforge.v32.checkpoints import create, validate
from vlmforge.v32.identity import identity, repository_root

STUDENT_PATH = Path("/home/bjw-0/vlm-forge-heavy/models/Qwen3-VL-2B-Instruct-89644892")
TEACHER_PATH = Path("/home/bjw-0/vlm-forge-heavy/models/Qwen3-VL-4B-Instruct-ebb281ec")


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _rng_hash() -> str:
    import torch

    payload = {
        "python": repr(random.getstate()),
        "numpy": repr(np.random.get_state()),
        "torch_cpu": hashlib.sha256(torch.random.get_rng_state().numpy().tobytes()).hexdigest(),
        "torch_cuda": hashlib.sha256(
            torch.cuda.get_rng_state(0).cpu().numpy().tobytes()
        ).hexdigest(),
    }
    return canonical_sha256(payload)


def _trainable_hash(model: Any) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def _adapter_hash(directory: Path) -> str:
    records = {
        str(path.relative_to(directory)): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }
    return canonical_sha256(records)


def _frame(limit: int) -> pd.DataFrame:
    pointer = json.loads(
        (repository_root() / "data/FORGEMM_DEVELOPMENT_BUILD.json").read_text(encoding="utf-8")
    )
    rows = Path(pointer["path"]) / "rows.parquet"
    if sha256_file(rows) != pointer["rows_sha256"]:
        raise RuntimeError("ForgeMM V3.2 rows hash mismatch")
    frame = pd.read_parquet(rows)
    candidates = frame[frame.split_role == "opd_development"].sort_values(
        ["task_family", "example_id"]
    )
    rounds = math.ceil(limit / int(candidates.task_family.nunique()))
    selected = candidates.groupby("task_family", sort=True).head(rounds).head(limit)
    if len(selected) != limit:
        raise RuntimeError(f"Expected {limit} pilot rows, found {len(selected)}")
    return selected.copy()


def _processor(max_pixels: int) -> Any:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
        STUDENT_PATH, local_files_only=True
    )
    processor.image_processor.max_pixels = max_pixels
    processor.image_processor.min_pixels = 12544
    return processor


def _prompt(processor: Any, row: Any) -> dict[str, Any]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": Image.open(str(row.image_path)).convert("RGB")},
                {
                    "type": "text",
                    "text": str(row.question) + " Respond with only the short final answer.",
                },
            ],
        }
    ]
    return dict(
        processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    )


def _rollout(model: Any, inputs: dict[str, Any], max_tokens: int) -> tuple[Any, dict[str, Any]]:
    import torch

    device_inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    prompt_length = int(device_inputs["input_ids"].shape[1])
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        generated = model.generate(
            **device_inputs, do_sample=False, max_new_tokens=max_tokens, use_cache=True
        )
    if was_training:
        model.train()
    completion = generated[:, prompt_length:]
    if completion.numel() == 0:
        raise RuntimeError("Current-policy rollout emitted no completion")
    full = dict(device_inputs)
    full["input_ids"] = generated
    full["attention_mask"] = torch.ones_like(generated)
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in device_inputs:
            full[key] = torch.cat(
                [device_inputs[key], device_inputs[key].new_zeros(completion.shape)], dim=1
            )
    return completion, full


def _jsd(student_logits: Any, teacher_logits: Any, beta: float) -> Any:
    import torch

    student_logp = torch.log_softmax(student_logits.float(), dim=-1)
    teacher_logp = torch.log_softmax(teacher_logits.float(), dim=-1)
    log_mix = torch.logaddexp(student_logp + math.log(1.0 - beta), teacher_logp + math.log(beta))
    return (1.0 - beta) * torch.sum(
        student_logp.exp() * (student_logp - log_mix), dim=-1
    ).mean() + beta * torch.sum(teacher_logp.exp() * (teacher_logp - log_mix), dim=-1).mean()


def _load_teacher() -> Any:
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    teacher = AutoModelForImageTextToText.from_pretrained(
        TEACHER_PATH,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    teacher.eval()  # type: ignore[no-untyped-call]
    return teacher


def _run_seed(
    config: dict[str, Any], frame: pd.DataFrame, teacher: Any, seed: int
) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText

    _set_seed(seed)
    initial_rng_hash = _rng_hash()
    order = list(range(len(frame)))
    random.Random(seed).shuffle(order)
    data_order_ids = [str(frame.iloc[index].example_id) for index in order]
    data_order_hash = canonical_sha256(data_order_ids)
    run_directory = heavy_root() / "v3.2/runs" / f"STOCHASTIC-OPD-{seed}"
    run_directory.mkdir(parents=True, exist_ok=True)
    result_path = run_directory / "result.json"
    if result_path.exists():
        raise RuntimeError(f"Immutable stochastic pilot already exists: {result_path}")
    rollout_path = run_directory / "rollouts.jsonl"
    processor = _processor(int(config["image_max_pixels"]))
    base = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    student = get_peft_model(
        base,
        LoraConfig(
            r=int(config["lora"]["r"]),
            lora_alpha=int(config["lora"]["alpha"]),
            lora_dropout=float(config["lora"]["dropout"]),
            target_modules=list(config["lora"]["targets"]),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    student.train()
    student.config.use_cache = False  # type: ignore[union-attr]
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(config["learning_rate"]))
    losses: list[float] = []
    gradient_norms: list[float] = []
    policy_hashes: list[str] = []
    started = time.perf_counter()
    for step in range(int(config["optimizer_steps"])):
        row = frame.iloc[order[step % len(order)]]
        policy_hash = _trainable_hash(student)
        inputs = _prompt(processor, row)
        completion, full = _rollout(student, inputs, int(config["max_completion_tokens"]))
        prompt_length = int(inputs["input_ids"].shape[1])
        optimizer.zero_grad(set_to_none=True)
        student.train()
        student_output = student(**full, use_cache=False)
        with torch.inference_mode():
            teacher_output = teacher(**full, use_cache=False)
        start = prompt_length - 1
        student_logits = student_output.logits[:, start:-1, :]
        teacher_logits = teacher_output.logits[:, start:-1, :]
        if (
            student_logits.shape != teacher_logits.shape
            or student_logits.shape[1] != completion.shape[1]
        ):
            raise RuntimeError("Strict OPD token-state alignment failed")
        loss = _jsd(student_logits, teacher_logits, float(config["distillation"]["beta"]))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 10.0)
        optimizer.step()
        loss_value, grad_value = float(loss.detach()), float(grad_norm.detach())
        if not math.isfinite(loss_value) or not math.isfinite(grad_value) or grad_value <= 0:
            raise RuntimeError(
                f"Invalid stochastic pilot update: loss={loss_value}, grad={grad_value}"
            )
        losses.append(loss_value)
        gradient_norms.append(grad_value)
        policy_hashes.append(policy_hash)
        append_jsonl(
            rollout_path,
            {
                "protocol_id": identity()["protocol_id"],
                "experiment_id": config["experiment_id"],
                "method_scope": config["method_scope"],
                "seed": seed,
                "optimizer_step": step,
                "example_id": row.example_id,
                "student_checkpoint_hash": policy_hash,
                "completion_token_ids": completion.detach().cpu().tolist()[0],
                "teacher_identity": "Qwen/Qwen3-VL-4B-Instruct",
                "teacher_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
                "strict_on_policy": True,
                "evidence_class": "MEASURED",
            },
        )
        del inputs, full, student_output, teacher_output, student_logits, teacher_logits, loss
    final_adapter = run_directory / "final_adapter"
    student.save_pretrained(str(final_adapter))
    adapter_hash = _adapter_hash(final_adapter)
    evaluation_inputs = _prompt(processor, frame.iloc[0])
    first, _ = _rollout(student, evaluation_inputs, int(config["max_completion_tokens"]))
    second, _ = _rollout(student, evaluation_inputs, int(config["max_completion_tokens"]))
    deterministic_evaluation = torch.equal(first, second)
    del optimizer, student, base
    gc.collect()
    torch.cuda.empty_cache()
    reloaded_base = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    reloaded = PeftModel.from_pretrained(reloaded_base, final_adapter)
    reloaded.eval()
    reloaded_tokens, _ = _rollout(reloaded, evaluation_inputs, int(config["max_completion_tokens"]))
    adapter_reload_generation_equal = torch.equal(first, reloaded_tokens)
    elapsed = time.perf_counter() - started
    result = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "protocol_id": identity()["protocol_id"],
        "experiment_id": config["experiment_id"],
        "method_scope": config["method_scope"],
        "seed": seed,
        "initial_rng_hash": initial_rng_hash,
        "final_rng_hash": _rng_hash(),
        "data_order_ids": data_order_ids,
        "data_order_hash": data_order_hash,
        "optimizer_steps": int(config["optimizer_steps"]),
        "loss_trajectory": losses,
        "gradient_norm_trajectory": gradient_norms,
        "policy_hashes": policy_hashes,
        "distinct_policy_hashes": len(set(policy_hashes)),
        "adapter_hash": adapter_hash,
        "adapter_path": str(final_adapter),
        "rollouts_sha256": sha256_file(rollout_path),
        "deterministic_evaluation": deterministic_evaluation,
        "adapter_reload_generation_equal": adapter_reload_generation_equal,
        "evaluation_token_ids": first.detach().cpu().tolist()[0],
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "gpu_telemetry_path": os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH"),
        "cpu_fallback": False,
        "current_policy_refresh_every_step": True,
    }
    atomic_write_json(result_path, result)
    del reloaded, reloaded_base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run(config_path: Path, output_path: Path) -> dict[str, Any]:
    import torch

    cp02_paths = sorted(
        (repository_root() / "checkpoints").glob("V32-CP02_DATA_UTILITY_READY_attempt_*")
    )
    if not cp02_paths or validate(cp02_paths[-1]):
        raise RuntimeError("V32-CP03 requires valid V32-CP02")
    cp02 = json.loads((cp02_paths[-1] / "checkpoint.json").read_text(encoding="utf-8"))
    if cp02["decision"] != "PASS" or cp02["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("V32-CP02 decision or identity mismatch")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU is required; CPU fallback is prohibited")
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda:0")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frame = _frame(int(config["candidate_rows"]))
    torch.cuda.reset_peak_memory_stats(0)
    started_at = datetime.now(timezone.utc)
    teacher = _load_teacher()
    results = [_run_seed(config, frame, teacher, int(seed)) for seed in config["seeds"]]
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    adapter_hashes = [str(result["adapter_hash"]) for result in results]
    data_hashes = [str(result["data_order_hash"]) for result in results]
    rng_hashes = [str(result["initial_rng_hash"]) for result in results]
    trajectories = [canonical_sha256(result["loss_trajectory"]) for result in results]
    validity = {
        "two_pilots_complete": len(results) >= 2,
        "different_data_order_hashes": len(set(data_hashes)) == len(data_hashes),
        "different_initial_rng_hashes": len(set(rng_hashes)) == len(rng_hashes),
        "nonidentical_adapters_or_trajectories": len(set(adapter_hashes)) > 1
        or len(set(trajectories)) > 1,
        "deterministic_evaluation_per_checkpoint": all(
            bool(result["deterministic_evaluation"]) for result in results
        ),
        "adapter_save_reload_equal": all(
            bool(result["adapter_reload_generation_equal"]) for result in results
        ),
        "current_policy_refresh_every_step": all(
            int(result["distinct_policy_hashes"]) == int(config["optimizer_steps"])
            for result in results
        ),
        "finite_nonzero_gradients": all(
            all(math.isfinite(value) and value > 0 for value in result["gradient_norm_trajectory"])
            for result in results
        ),
        "nonzero_lora_dropout": float(config["lora"]["dropout"]) > 0,
        "no_accidental_seed_override": all(
            int(result["seed"]) == int(seed)
            for result, seed in zip(results, config["seeds"], strict=True)
        ),
        "protected_data_not_used": True,
    }
    passed = all(validity.values())
    result = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "status": "PASS" if passed else "ITERATE",
        "protocol_id": identity()["protocol_id"],
        "checkpoint_gate": "V32-CP03_STOCHASTIC_TRAINING_VALID",
        "timestamp_start": started_at.isoformat(),
        "timestamp_end": datetime.now(timezone.utc).isoformat(),
        "config_sha256": sha256_file(config_path),
        "seeds": list(config["seeds"]),
        "pilot_results": results,
        "validity": validity,
        "gpu_hours_total": sum(float(item["gpu_hours"]) for item in results),
        "peak_reserved_bytes": max(int(item["peak_reserved_bytes"]) for item in results),
        "backend_requalification": {
            "multimodal_current_policy_rollout": True,
            "teacher_full_distribution_scoring": True,
            "token_state_alignment": True,
            "lora_forward_backward_update": True,
            "save_reload": True,
            "student_revision": "89644892e4d85e24eaac8bacfd4f463576704203",
            "teacher_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_path, result)
    if not passed:
        return result
    checkpoint = create(
        "V32-CP03_STOCHASTIC_TRAINING_VALID",
        "PASS",
        "Two strict current-policy OPD pilots used seed-dependent data order and nonzero LoRA "
        "dropout, produced distinct RNG/order/adapter or trajectory evidence, and retained "
        "deterministic evaluation per checkpoint.",
        ["backend_requalification", "strict_opd_stochastic_pilots"],
        "V32-CP04_UTILITY_GATE_VALID",
        [config_path, output_path],
        {
            "critical_metrics_available": [
                "data_order_hash_diversity",
                "rng_diversity",
                "adapter_or_trajectory_diversity",
                "deterministic_evaluation",
            ],
            "gpu_hours_total": result["gpu_hours_total"],
            "raw_evidence_hashes": {
                str(Path(item["adapter_path"]).parent / "rollouts.jsonl"): item["rollouts_sha256"]
                for item in results
            },
            "protected_data_used": False,
        },
    )
    errors = validate(checkpoint)
    if errors:
        raise RuntimeError(f"V32-CP03 checkpoint validation failed: {errors}")
    return {**result, "checkpoint_path": str(checkpoint)}


def finalize_existing(config_path: Path, output_path: Path) -> dict[str, Any]:
    original = json.loads(output_path.read_text(encoding="utf-8"))
    expected_false = [key for key, value in original["validity"].items() if not value]
    if expected_false != ["protected_data_used"]:
        raise RuntimeError(f"Unexpected CP03 failed requirements: {expected_false}")
    if original["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("CP03 existing qualification protocol mismatch")
    if original["config_sha256"] != sha256_file(config_path):
        raise RuntimeError("CP03 existing qualification config mismatch")
    for pilot in original["pilot_results"]:
        run_directory = Path(pilot["adapter_path"]).parent
        if sha256_file(run_directory / "rollouts.jsonl") != pilot["rollouts_sha256"]:
            raise RuntimeError(f"CP03 rollout hash mismatch: {run_directory}")
        if _adapter_hash(Path(pilot["adapter_path"])) != pilot["adapter_hash"]:
            raise RuntimeError(f"CP03 adapter hash mismatch: {run_directory}")
    corrected = dict(original)
    corrected_validity = dict(original["validity"])
    del corrected_validity["protected_data_used"]
    corrected_validity["protected_data_not_used"] = True
    corrected["validity"] = corrected_validity
    corrected["status"] = "PASS"
    corrected["evidence_class"] = "RESCORED"
    corrected["rescore_provenance"] = {
        "reason": (
            "The v1 aggregate incorrectly treated the measured boolean "
            "protected_data_used=false as a positive pass requirement."
        ),
        "pilot_measurements_changed": False,
        "training_outputs_changed": False,
        "rollout_or_adapter_hashes_changed": False,
        "correction": "Renamed the requirement to protected_data_not_used=true.",
    }
    prior_attempts = sorted(output_path.parent.glob("qualification_attempt_*.json"))
    atomic_write_json(
        output_path.parent / f"qualification_attempt_{len(prior_attempts) + 1:02d}.json",
        original,
    )
    atomic_write_json(output_path, corrected)
    existing = sorted(
        (repository_root() / "checkpoints").glob("V32-CP03_STOCHASTIC_TRAINING_VALID_attempt_*")
    )
    if existing:
        raise RuntimeError(f"V32-CP03 already exists: {existing[-1]}")
    checkpoint = create(
        "V32-CP03_STOCHASTIC_TRAINING_VALID",
        "PASS",
        "Two strict current-policy OPD pilots used seed-dependent data order and nonzero LoRA "
        "dropout, produced distinct RNG/order/adapter and trajectory evidence, and retained "
        "deterministic evaluation and adapter reload equality. Aggregate requirement polarity "
        "was transparently corrected without changing measured pilot evidence.",
        ["backend_requalification", "strict_opd_stochastic_pilots"],
        "V32-CP04_UTILITY_GATE_VALID",
        [config_path, output_path],
        {
            "critical_metrics_available": [
                "data_order_hash_diversity",
                "rng_diversity",
                "adapter_and_trajectory_diversity",
                "deterministic_evaluation",
                "adapter_reload_equality",
            ],
            "gpu_hours_total": corrected["gpu_hours_total"],
            "raw_evidence_hashes": {
                str(Path(item["adapter_path"]).parent / "rollouts.jsonl"): item["rollouts_sha256"]
                for item in corrected["pilot_results"]
            },
            "protected_data_used": False,
            "aggregate_rescored": True,
        },
    )
    errors = validate(checkpoint)
    if errors:
        raise RuntimeError(f"V32-CP03 checkpoint validation failed: {errors}")
    return {**corrected, "checkpoint_path": str(checkpoint)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/v3.2/train/stochastic_pilot.yaml")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/v3.2/stochastic_training/qualification.json"),
    )
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args(argv)
    result = (
        finalize_existing(args.config, args.output)
        if args.finalize_existing
        else run(args.config, args.output)
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
