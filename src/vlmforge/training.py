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
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from vlmforge.io import append_jsonl, atomic_write_json, sha256_file
from vlmforge.paths import heavy_root, repo_root


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU is required; CPU fallback is prohibited")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090 Laptop GPU":
        raise RuntimeError(f"Unexpected GPU: {torch.cuda.get_device_name(0)}")


def _backend() -> dict[str, Any]:
    path = repo_root() / "artifacts/backend/BACKEND_LOCK.json"
    if not path.exists():
        raise RuntimeError("Backend is not locked")
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _locked_model_paths() -> tuple[Path, Path]:
    backend = _backend()
    candidates = sorted((repo_root() / "configs/backend").glob("*.yaml"))
    matches = [path for path in candidates if sha256_file(path) == backend["config_hash"]]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one locked backend config, found {len(matches)}")
    config = _config(matches[0])
    identities = [
        ("student", "student_model", "student_revision"),
        ("teacher", "teacher_model", "teacher_revision"),
    ]
    for role, model_key, revision_key in identities:
        if (
            config[role]["model_id"] != backend[model_key]
            or config[role]["revision"] != backend[revision_key]
        ):
            raise RuntimeError(f"Locked {role} identity differs from backend config")
    return Path(config["student"]["local_path"]), Path(config["teacher"]["local_path"])


def _config(path: Path) -> dict[str, Any]:
    payload = cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))
    payload["__config_path__"] = str(path.resolve())
    return payload


def _frame(role: str, limit: int) -> pd.DataFrame:
    pointer = json.loads(
        (repo_root() / "data/manifests/FORGEMM_DEVELOPMENT_BUILD.json").read_text(encoding="utf-8")
    )
    frame = pd.read_parquet(Path(pointer["path"]) / "rows.parquet")
    selected = frame[frame.split_role == role].sort_values("example_id").head(limit).copy()
    if len(selected) != limit:
        raise RuntimeError(f"Requested {limit} rows for {role}, found {len(selected)}")
    return selected


def _processor(path: Path, max_pixels: int) -> Any:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(path, local_files_only=True)  # type: ignore[no-untyped-call]
    processor.image_processor.max_pixels = max_pixels
    processor.image_processor.min_pixels = 12544
    return processor


def _parse(text: str) -> str:
    normalized = " ".join(text.strip().lower().split())
    for prefix in ["answer:", "the answer is"]:
        if prefix in normalized:
            normalized = normalized.rsplit(prefix, maxsplit=1)[-1].strip()
    return normalized.strip(" .,:;!\n\t")


def preflight_data(config_path: Path, output: Path) -> dict[str, Any]:
    from datasets import Dataset  # type: ignore[import-untyped]
    from trl.data_utils import prepare_multimodal_messages
    from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

    config = _config(config_path)
    student_path, _ = _locked_model_paths()
    frame = _frame(config["dataset_role"], 2)
    images = [Image.open(str(path)).convert("RGB") for path in frame.image_path]
    messages = [
        [
            {"role": "user", "content": str(row.question)},
            {"role": "assistant", "content": f"ANSWER: {row.answer}"},
        ]
        for row in frame.itertuples()
    ]
    dataset = Dataset.from_dict({"messages": messages, "image": images})
    processor = _processor(student_path, config["image_max_pixels"])
    collator = DataCollatorForVisionLanguageModeling(
        processor=processor, max_length=config["max_length"]
    )
    batch = collator([dataset[0], dataset[1]])
    prepared_prompt = prepare_multimodal_messages(
        [{"role": "user", "content": str(frame.iloc[0].question)}], images=[images[0]]
    )
    prompt_text = processor.apply_chat_template(prepared_prompt, add_generation_prompt=True)
    prompt_batch = processor(images=[images[0]], text=[prompt_text], return_tensors="pt")
    required = [
        "input_ids" in batch,
        "attention_mask" in batch,
        "labels" in batch,
        "pixel_values" in batch,
        "image_grid_thw" in batch,
        "pixel_values" in prompt_batch,
        "image_grid_thw" in prompt_batch,
    ]
    if not all(required):
        raise RuntimeError(f"Multimodal data preflight failed: {required}")
    result = {
        "evidence_class": "MEASURED",
        "status": "PASS",
        "config_sha256": sha256_file(config_path),
        "student_model": _backend()["student_model"],
        "examples": len(dataset),
        "sft_input_shape": list(batch["input_ids"].shape),
        "sft_pixel_shape": list(batch["pixel_values"].shape),
        "sft_image_grid_thw": batch["image_grid_thw"].tolist(),
        "opd_prompt_input_shape": list(prompt_batch["input_ids"].shape),
        "opd_prompt_pixel_shape": list(prompt_batch["pixel_values"].shape),
        "opd_prompt_image_grid_thw": prompt_batch["image_grid_thw"].tolist(),
        "protected_data_used": False,
        "timestamp": _now(),
    }
    atomic_write_json(output, result)
    return result


def _manifest_files(directory: Path) -> dict[str, str]:
    return {
        str(path.relative_to(directory)): sha256_file(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and "/checkpoint-" not in str(path)
    }


def _write_recovery_manifest(
    run_dir: Path,
    config: dict[str, Any],
    state: str,
    global_step: int,
    latest_checkpoint: str | None,
    gpu_hours: float,
) -> None:
    backend = _backend()
    checkpoints = sorted(run_dir.glob("checkpoint-*"))
    atomic_write_json(
        run_dir / "CHECKPOINT_MANIFEST.json",
        {
            "run_id": config["experiment_id"],
            "experiment_id": config["experiment_id"],
            "protocol_id": json.loads(
                (repo_root() / "artifacts/controller/STATE.json").read_text(encoding="utf-8")
            )["protocol_id"],
            "seed": config["seed"],
            "method": config["method"],
            "model_hash": backend["student_manifest_hash"],
            "teacher_hash": backend["teacher_manifest_hash"],
            "data_hash": json.loads(
                (repo_root() / "data/manifests/FORGEMM_DEVELOPMENT_BUILD.json").read_text(
                    encoding="utf-8"
                )
            )["row_file_hash"],
            "config_hash": sha256_file(Path(config["__config_path__"])),
            "global_step": global_step,
            "planned_steps": config.get("max_steps", 0),
            "latest_valid_checkpoint": latest_checkpoint,
            "available_checkpoints": [str(path) for path in checkpoints],
            "best_checkpoint": None,
            "final_checkpoint": (
                str(run_dir / "final_adapter")
                if state == "COMPLETE" and (run_dir / "final_adapter").exists()
                else None
            ),
            "state": state,
            "last_heartbeat": _now(),
            "gpu_hours_accumulated": gpu_hours,
            "resume_count": 0,
        },
    )


def _generate_one(
    model: Any, processor: Any, image: Image.Image, question: str, max_new: int
) -> tuple[str, list[int], float]:
    import torch

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    prompt_length = inputs["input_ids"].shape[1]
    start = time.perf_counter()
    with torch.no_grad():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new)
    latency = time.perf_counter() - start
    ids = output[0, prompt_length:].detach().cpu().tolist()
    return processor.decode(ids, skip_special_tokens=True), ids, latency


def _evaluate_model(
    model: Any,
    processor: Any,
    run_dir: Path,
    method: str,
    seed: int,
    max_examples: int = 8,
    max_new_tokens: int = 12,
    answer_instruction: str = "",
) -> dict[str, Any]:
    frame = _frame("development", max_examples)
    raw_path = run_dir / "raw_predictions.jsonl"
    if raw_path.exists():
        raise FileExistsError(f"Raw predictions are immutable: {raw_path}")
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    correct = 0
    latencies: list[float] = []
    for row in frame.itertuples():
        image = Image.open(str(row.image_path)).convert("RGB")
        output, token_ids, latency = _generate_one(
            model, processor, image, str(row.question) + answer_instruction, max_new_tokens
        )
        parsed, expected = _parse(output), _parse(str(row.answer))
        is_correct = parsed == expected
        correct += int(is_correct)
        latencies.append(latency)
        append_jsonl(
            raw_path,
            {
                "run_id": run_dir.name,
                "experiment_id": run_dir.name,
                "evidence_class": "MEASURED",
                "method": method,
                "seed": seed,
                "dataset": "forgemm_synth",
                "example_id": row.example_id,
                "image_sha256": row.image_sha256,
                "question_sha256": row.question_sha256,
                "raw_output": output,
                "output_token_ids": token_ids,
                "parsed_answer": parsed,
                "ground_truth": expected,
                "correct": is_correct,
                "latency_seconds": latency,
            },
        )
    return {
        "examples": len(frame),
        "correct": correct,
        "accuracy": correct / len(frame),
        "mean_latency_seconds": sum(latencies) / len(latencies),
        "raw_predictions_sha256": sha256_file(raw_path),
    }


def evaluate_base(config_path: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    backend = _backend()
    student_path, _ = _locked_model_paths()
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    frame = _frame(config["dataset_role"], config["max_examples"])
    processor = _processor(student_path, config["image_max_pixels"])
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()  # type: ignore[no-untyped-call]
    raw_path = run_dir / "raw_predictions.jsonl"
    if raw_path.exists():
        raise FileExistsError(f"Raw predictions are immutable: {raw_path}")
    correct = 0
    latencies = []
    for row in frame.itertuples():
        image = Image.open(str(row.image_path)).convert("RGB")
        output, token_ids, latency = _generate_one(
            model, processor, image, str(row.question), config["max_new_tokens"]
        )
        parsed = _parse(output)
        expected = _parse(str(row.answer))
        is_correct = parsed == expected
        correct += int(is_correct)
        latencies.append(latency)
        append_jsonl(
            raw_path,
            {
                "run_id": config["experiment_id"],
                "experiment_id": config["experiment_id"],
                "evidence_class": "MEASURED",
                "model_id": backend["student_model"],
                "method": "M0",
                "seed": config["seed"],
                "dataset": "forgemm_synth",
                "example_id": row.example_id,
                "image_sha256": row.image_sha256,
                "question_sha256": row.question_sha256,
                "raw_output": output,
                "output_token_ids": token_ids,
                "parsed_answer": parsed,
                "ground_truth": expected,
                "correct": is_correct,
                "latency_seconds": latency,
            },
        )
    elapsed = time.perf_counter() - started
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "method": "M0",
        "seed": config["seed"],
        "examples": len(frame),
        "correct": correct,
        "accuracy": correct / len(frame),
        "mean_latency_seconds": sum(latencies) / len(latencies),
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "raw_predictions_sha256": sha256_file(raw_path),
        "config_sha256": sha256_file(config_path),
    }
    atomic_write_json(run_dir / "result.json", result)
    _write_recovery_manifest(run_dir, config, "COMPLETE", 0, None, elapsed / 3600)
    return result


def train_sft(config_path: Path) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    student_path, _ = _locked_model_paths()
    frame = _frame(config["dataset_role"], config["max_examples"])
    images = [Image.open(str(path)).convert("RGB") for path in frame.image_path]
    messages = [
        [
            {"role": "user", "content": str(row.question)},
            {"role": "assistant", "content": f"ANSWER: {row.answer}"},
        ]
        for row in frame.itertuples()
    ]
    dataset = Dataset.from_dict(
        {"messages": messages, "image": images, "example_id": frame.example_id.tolist()}
    )
    processor = _processor(student_path, config["image_max_pixels"])
    model = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    args = SFTConfig(
        output_dir=str(run_dir),
        max_steps=config["max_steps"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        bf16=True,
        gradient_checkpointing=True,
        max_length=config["max_length"],
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=config["checkpoint_steps"],
        save_total_limit=2,
        report_to="none",
        seed=config["seed"],
        data_seed=config["seed"],
        remove_unused_columns=False,
        shuffle_dataset=False,
    )
    peft = LoraConfig(
        r=config["lora"]["r"],
        lora_alpha=config["lora"]["alpha"],
        lora_dropout=config["lora"]["dropout"],
        target_modules=config["lora"]["targets"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    _write_recovery_manifest(run_dir, config, "RUNNING", 0, None, 0.0)
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=peft,
    )
    output = trainer.train()
    final_dir = run_dir / "final_adapter"
    trainer.save_model(final_dir)
    diagnostic = _evaluate_model(
        trainer.accelerator.unwrap_model(trainer.model),
        processor,
        run_dir,
        "M1",
        config["seed"],
    )
    elapsed = time.perf_counter() - started
    metrics = {
        key: float(value) for key, value in output.metrics.items() if isinstance(value, int | float)
    }
    finite_losses = [
        float(record["loss"])
        for record in trainer.state.log_history
        if "loss" in record and math.isfinite(float(record["loss"]))
    ]
    if not finite_losses or trainer.state.global_step != config["max_steps"]:
        raise RuntimeError("SFT did not complete with finite logged loss")
    checkpoints = sorted(run_dir.glob("checkpoint-*"))
    latest = str(checkpoints[-1]) if checkpoints else None
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "method": "M1",
        "seed": config["seed"],
        "global_step": trainer.state.global_step,
        "finite_losses": finite_losses,
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "adapter_hashes": _manifest_files(final_dir),
        "config_sha256": sha256_file(config_path),
        "dataset_examples": len(dataset),
        "diagnostic_evaluation": diagnostic,
    }
    atomic_write_json(run_dir / "result.json", result)
    _write_recovery_manifest(
        run_dir, config, "COMPLETE", trainer.state.global_step, latest, elapsed / 3600
    )
    return result


def _quantized_teacher(path: Path) -> Any:
    import torch
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    quantization = BitsAndBytesConfig(  # type: ignore[no-untyped-call]
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    return AutoModelForImageTextToText.from_pretrained(
        path,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )


def train_offline_kd(config_path: Path) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    student_path, teacher_path = _locked_model_paths()
    frame = _frame(config["dataset_role"], config["max_examples"])
    processor = _processor(student_path, config["image_max_pixels"])
    teacher_processor = _processor(teacher_path, config["image_max_pixels"])
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    raw_teacher = run_dir / "teacher_trajectories.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if raw_teacher.exists():
        for line in raw_teacher.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            existing[record["example_id"]] = record
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(0)
    teacher = _quantized_teacher(teacher_path)
    teacher.eval()
    trajectories: list[str] = []
    for row in frame.itertuples():
        example_id = str(row.example_id)
        if example_id in existing:
            trajectories.append(str(existing[example_id]["raw_output"]))
            continue
        image = Image.open(str(row.image_path)).convert("RGB")
        output, token_ids, latency = _generate_one(
            teacher,
            teacher_processor,
            image,
            str(row.question),
            config["max_new_tokens"],
        )
        if not output.strip():
            raise RuntimeError(f"Teacher emitted an empty trajectory for {row.example_id}")
        trajectories.append(output)
        append_jsonl(
            raw_teacher,
            {
                "experiment_id": config["experiment_id"],
                "evidence_class": "MEASURED",
                "example_id": row.example_id,
                "teacher_id": _backend()["teacher_model"],
                "teacher_revision": _backend()["teacher_revision"],
                "raw_output": output,
                "output_token_ids": token_ids,
                "latency_seconds": latency,
                "timestamp": _now(),
            },
        )
    teacher_peak_allocated = torch.cuda.max_memory_allocated(0)
    teacher_peak_reserved = torch.cuda.max_memory_reserved(0)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    images = [Image.open(str(path)).convert("RGB") for path in frame.image_path]
    messages = [
        [
            {"role": "user", "content": str(row.question)},
            {"role": "assistant", "content": output},
        ]
        for row, output in zip(frame.itertuples(), trajectories, strict=True)
    ]
    dataset = Dataset.from_dict(
        {"messages": messages, "image": images, "example_id": frame.example_id.tolist()}
    )
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    m1_adapter = (
        heavy_root() / "runs" / config.get("initial_adapter_run_id", "M1-S1-1729") / "final_adapter"
    )
    if not m1_adapter.exists():
        raise RuntimeError("M2 requires the M1 adapter")
    student = PeftModel.from_pretrained(base, m1_adapter, is_trainable=True)
    args = SFTConfig(
        output_dir=str(run_dir),
        max_steps=config["max_steps"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        bf16=True,
        gradient_checkpointing=True,
        max_length=config["max_length"],
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=config["checkpoint_steps"],
        save_total_limit=2,
        report_to="none",
        seed=config["seed"],
        data_seed=config["seed"],
        remove_unused_columns=False,
        shuffle_dataset=False,
    )
    _write_recovery_manifest(run_dir, config, "RUNNING", 0, None, 0.0)
    trainer = SFTTrainer(
        model=student,
        args=args,
        train_dataset=dataset,
        processing_class=processor,
    )
    train_output = trainer.train()
    final_dir = run_dir / "final_adapter"
    trainer.save_model(final_dir)
    diagnostic = _evaluate_model(
        trainer.accelerator.unwrap_model(trainer.model),
        processor,
        run_dir,
        "M2_offline_sequence_KD",
        config["seed"],
    )
    elapsed = time.perf_counter() - started
    finite_losses = [
        float(record["loss"])
        for record in trainer.state.log_history
        if "loss" in record and math.isfinite(float(record["loss"]))
    ]
    if not finite_losses or trainer.state.global_step != config["max_steps"]:
        raise RuntimeError("Offline sequence KD did not complete with finite logged loss")
    checkpoints = sorted(run_dir.glob("checkpoint-*"))
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "method": "M2_offline_sequence_KD",
        "strict_full_distribution_kd": False,
        "teacher_trajectories_fixed_before_student_updates": True,
        "seed": config["seed"],
        "global_step": trainer.state.global_step,
        "finite_losses": finite_losses,
        "metrics": {
            key: float(value)
            for key, value in train_output.metrics.items()
            if isinstance(value, int | float)
        },
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": max(teacher_peak_allocated, torch.cuda.max_memory_allocated(0)),
        "peak_reserved_bytes": max(teacher_peak_reserved, torch.cuda.max_memory_reserved(0)),
        "teacher_trajectories_sha256": sha256_file(raw_teacher),
        "teacher_calls": len(frame),
        "teacher_tokens": sum(
            len(record.get("output_token_ids", []))
            for record in (
                json.loads(line) for line in raw_teacher.read_text(encoding="utf-8").splitlines()
            )
        ),
        "adapter_hashes": _manifest_files(final_dir),
        "config_sha256": sha256_file(config_path),
        "diagnostic_evaluation": diagnostic,
    }
    atomic_write_json(run_dir / "result.json", result)
    latest = str(checkpoints[-1]) if checkpoints else None
    _write_recovery_manifest(
        run_dir, config, "COMPLETE", trainer.state.global_step, latest, elapsed / 3600
    )
    return result


def _trainable_hash(model: Any) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_opd(config_path: Path) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    from trl.trainer.distillation_config import DistillationConfig
    from trl.trainer.distillation_trainer import DistillationTrainer

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    student_path, teacher_path = _locked_model_paths()
    candidate_examples = int(config.get("candidate_examples", config["max_examples"]))
    frame = _frame(config["dataset_role"], candidate_examples)
    if "example_ids" in config:
        requested_ids = [str(value) for value in config["example_ids"]]
        indexed = frame.set_index("example_id", drop=False)
        missing = sorted(set(requested_ids) - set(indexed.index))
        if missing:
            raise RuntimeError(
                f"Configured OPD examples are absent from the candidate pool: {missing}"
            )
        frame = indexed.loc[requested_ids].reset_index(drop=True)
    elif len(frame) > int(config["max_examples"]):
        frame = frame.head(int(config["max_examples"])).copy()
    images = [Image.open(str(path)).convert("RGB") for path in frame.image_path]
    prompts = [
        [
            {
                "role": "user",
                "content": str(question) + config.get("answer_instruction", ""),
            }
        ]
        for question in frame.question
    ]
    dataset = Dataset.from_dict(
        {"prompt": prompts, "image": images, "example_id": frame.example_id.tolist()}
    )
    processor = _processor(student_path, config["image_max_pixels"])
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    m1_adapter = (
        heavy_root() / "runs" / config.get("initial_adapter_run_id", "M1-S1-1729") / "final_adapter"
    )
    if not m1_adapter.exists():
        raise RuntimeError("M3 requires the M1 adapter")
    student = PeftModel.from_pretrained(base, m1_adapter, is_trainable=True)
    teacher = _quantized_teacher(teacher_path)
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    rollout_path = run_dir / "rollouts.jsonl"
    if rollout_path.exists():
        raise FileExistsError(f"Pilot rollout evidence is immutable: {rollout_path}")
    backend = _backend()

    class ProvenanceTrainer(DistillationTrainer):
        def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, Any]:
            policy_hash = _trainable_hash(self.model)
            generated = super()._generate_and_score_completions(inputs)
            completion_ids = generated["completion_ids"].detach().cpu()
            completion_mask = generated["completion_mask"].detach().cpu()
            for index, example in enumerate(inputs):
                valid = completion_ids[index][completion_mask[index].bool()].tolist()
                append_jsonl(
                    rollout_path,
                    {
                        "experiment_id": config["experiment_id"],
                        "evidence_class": "MEASURED",
                        "student_checkpoint_hash": policy_hash,
                        "policy_step": self.state.global_step,
                        "generation_config": {
                            "do_sample": False,
                            "max_completion_length": config["max_completion_length"],
                            "temperature": config["temperature"],
                        },
                        "generation_seed": config["seed"],
                        "prompt_identity": example.get("example_id"),
                        "completion_token_ids": valid,
                        "rollout_timestamp": _now(),
                        "teacher_identity": backend["teacher_model"],
                        "teacher_revision": backend["teacher_revision"],
                        "teacher_scoring_config": {
                            "divergence": "generalized_JSD",
                            "beta": config["beta"],
                            "temperature": config["temperature"],
                        },
                        "training_step_interval": config["rollout_refresh_optimizer_steps"],
                    },
                )
            return generated

    args = DistillationConfig(
        output_dir=str(run_dir),
        max_steps=config["max_steps"],
        per_device_train_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=config["checkpoint_steps"],
        save_total_limit=2,
        report_to="none",
        seed=config["seed"],
        data_seed=config["seed"],
        remove_unused_columns=False,
        shuffle_dataset=False,
        max_completion_length=config["max_completion_length"],
        generation_kwargs={"do_sample": False},
        beta=config["beta"],
        temperature=config["temperature"],
        use_vllm=False,
        log_completions=True,
    )
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    _write_recovery_manifest(run_dir, config, "RUNNING", 0, None, 0.0)
    trainer = ProvenanceTrainer(
        model=student,
        teacher_model=teacher,
        args=args,
        train_dataset=dataset,
        processing_class=processor,
    )
    train_output = trainer.train()
    final_dir = run_dir / "final_adapter"
    trainer.save_model(final_dir)
    diagnostic = _evaluate_model(
        trainer.accelerator.unwrap_model(trainer.model),
        processor,
        run_dir,
        "M3_uniform_strict_OPD",
        config["seed"],
        answer_instruction=config.get("diagnostic_answer_instruction", ""),
    )
    elapsed = time.perf_counter() - started
    finite_losses = [
        float(record["loss"])
        for record in trainer.state.log_history
        if "loss" in record and math.isfinite(float(record["loss"]))
    ]
    rollout_records = [
        json.loads(line) for line in rollout_path.read_text(encoding="utf-8").splitlines()
    ]
    policy_steps = sorted({int(record["policy_step"]) for record in rollout_records})
    policy_hashes = {record["student_checkpoint_hash"] for record in rollout_records}
    teacher_tokens = sum(len(record["completion_token_ids"]) for record in rollout_records)
    if not finite_losses or trainer.state.global_step != config["max_steps"]:
        raise RuntimeError("M3 did not complete with finite loss")
    if policy_steps != list(range(config["max_steps"])) or len(policy_hashes) < config["max_steps"]:
        raise RuntimeError(
            "Strict current-policy refresh proof failed: "
            f"steps={policy_steps}, hashes={len(policy_hashes)}"
        )
    checkpoints = sorted(run_dir.glob("checkpoint-*"))
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "method": "M3_uniform_strict_OPD",
        "strict_on_policy": True,
        "seed": config["seed"],
        "global_step": trainer.state.global_step,
        "finite_losses": finite_losses,
        "metrics": {
            key: float(value)
            for key, value in train_output.metrics.items()
            if isinstance(value, int | float)
        },
        "rollout_policy_steps": policy_steps,
        "distinct_policy_hashes": len(policy_hashes),
        "rollout_refresh_optimizer_steps": config["rollout_refresh_optimizer_steps"],
        "rollouts_sha256": sha256_file(rollout_path),
        "teacher_calls": len(rollout_records),
        "teacher_tokens": teacher_tokens,
        "student_generated_tokens": teacher_tokens,
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "adapter_hashes": _manifest_files(final_dir),
        "config_sha256": sha256_file(config_path),
        "vocab_identity": backend["processor_tokenizer_identity"],
        "protected_data_used": False,
        "cpu_fallback": False,
        "diagnostic_evaluation": diagnostic,
    }
    atomic_write_json(run_dir / "result.json", result)
    latest = str(checkpoints[-1]) if checkpoints else None
    _write_recovery_manifest(
        run_dir, config, "COMPLETE", trainer.state.global_step, latest, elapsed / 3600
    )
    return result


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("WANDB_MODE", "offline")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["m0", "m1", "m2", "m3"]:
        command = sub.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
    preflight = sub.add_parser("preflight-data")
    preflight.add_argument("--config", type=Path, required=True)
    preflight.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    actions = {
        "m0": evaluate_base,
        "m1": train_sft,
        "m2": train_offline_kd,
        "m3": train_opd,
    }
    result = (
        preflight_data(args.config, args.output)
        if args.command == "preflight-data"
        else actions[args.command](args.config)
    )
    print(json.dumps(result, indent=2))
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
