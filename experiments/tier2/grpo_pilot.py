from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from vlmforge.io import atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root


def _parse(text: str) -> str:
    normalized = " ".join(text.strip().lower().split())
    for prefix in ["answer:", "the answer is"]:
        if prefix in normalized:
            normalized = normalized.rsplit(prefix, maxsplit=1)[-1].strip()
    return normalized.strip(" .,:;!\n\t")


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for message in completion:
            content = message.get("content", "") if isinstance(message, dict) else message
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                parts.extend(
                    str(block.get("text", ""))
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
        return " ".join(parts)
    return str(completion)


def _trainable_hash(model: Any) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode("utf-8"))
            digest.update(parameter.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def run(config_path: Path) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from trl import GRPOConfig, GRPOTrainer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU is required; CPU fallback is prohibited")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090 Laptop GPU":
        raise RuntimeError(f"Unexpected GPU: {torch.cuda.get_device_name(0)}")
    config = cast(dict[str, Any], yaml.safe_load(config_path.read_text(encoding="utf-8")))
    if not config["tier1_protocol_closed"] or config["protected_data_used"]:
        raise RuntimeError("M8 must remain separate from closed Tier-1 protected evidence")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    backend = json.loads((repo_root() / "artifacts/backend/BACKEND_LOCK.json").read_text())
    backend_config = cast(
        dict[str, Any],
        yaml.safe_load((repo_root() / "configs/backend/qwen3_vl.yaml").read_text()),
    )
    student_path = Path(backend_config["student"]["local_path"])
    initial_adapter = (
        heavy_root() / "runs" / str(config["initial_adapter_run_id"]) / "final_adapter"
    )
    run_dir = heavy_root() / "runs" / str(config["experiment_id"])
    if run_dir.exists():
        raise FileExistsError(f"Immutable optional run already exists: {run_dir}")
    run_dir.mkdir(parents=True)

    development = json.loads(
        (repo_root() / "data/manifests/FORGEMM_DEVELOPMENT_BUILD.json").read_text()
    )
    frame = pd.read_parquet(Path(development["path"]) / "rows.parquet")
    frame = (
        frame[frame.split_role == config["dataset_role"]]
        .sort_values("example_id")
        .head(int(config["max_examples"]))
    )
    if len(frame) != int(config["max_examples"]):
        raise RuntimeError("Insufficient development rows for M8 pilot")
    dataset = Dataset.from_dict(
        {
            "prompt": [
                [
                    {
                        "role": "user",
                        "content": f"{row.question} Answer with only the final answer.",
                    }
                ]
                for row in frame.itertuples()
            ],
            "image": [Image.open(str(path)).convert("RGB") for path in frame.image_path],
            "answer": frame.answer.astype(str).tolist(),
            "example_id": frame.example_id.astype(str).tolist(),
        }
    )

    processor = AutoProcessor.from_pretrained(student_path, local_files_only=True)
    processor.image_processor.max_pixels = int(config["image_max_pixels"])
    processor.image_processor.min_pixels = 12544
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, initial_adapter, is_trainable=True)

    observed: list[dict[str, Any]] = []

    def exact_reward(completions: list[Any], answer: list[str], **_: Any) -> list[float]:
        texts = [_completion_text(completion) for completion in completions]
        rewards = [
            float(_parse(text) == _parse(expected))
            for text, expected in zip(texts, answer, strict=True)
        ]
        observed.extend(
            {"completion": text, "answer": expected, "reward": reward}
            for text, expected, reward in zip(texts, answer, rewards, strict=True)
        )
        return rewards

    arguments = GRPOConfig(
        output_dir=str(run_dir / "trainer"),
        max_steps=int(config["max_steps"]),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        num_generations=int(config["num_generations"]),
        learning_rate=float(config["learning_rate"]),
        max_completion_length=int(config["max_completion_length"]),
        beta=float(config["beta"]),
        temperature=float(config["temperature"]),
        top_p=float(config["top_p"]),
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        shuffle_dataset=False,
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        use_vllm=False,
        seed=seed,
        data_seed=seed,
    )
    torch.cuda.reset_peak_memory_stats(0)
    before_hash = _trainable_hash(model)
    started = time.perf_counter()
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=exact_reward,
        args=arguments,
        train_dataset=dataset,
        processing_class=processor,
    )
    output = trainer.train()
    elapsed = time.perf_counter() - started
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    after_hash = _trainable_hash(unwrapped)
    final_dir = run_dir / "final_adapter"
    trainer.save_model(final_dir)
    finite_metrics = all(
        math.isfinite(float(value))
        for key, value in output.metrics.items()
        if isinstance(value, (int, float)) and key not in {"epoch"}
    )
    parent_protocol = json.loads(
        (repo_root() / "artifacts/controller/STATE.json").read_text(encoding="utf-8")
    )["protocol_id"]
    optional_protocol = canonical_sha256(
        {"parent_protocol": parent_protocol, "config_sha256": sha256_file(config_path)}
    )
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "tier": 2,
        "parent_tier1_protocol": parent_protocol,
        "optional_protocol_id": optional_protocol,
        "tier1_evidence_modified": False,
        "protected_data_used": False,
        "device": "cuda:0",
        "model": backend["student_model"],
        "initial_adapter": str(initial_adapter),
        "config_sha256": sha256_file(config_path),
        "dataset_hash": development["row_file_hash"],
        "steps": int(output.global_step),
        "reward": config["reward"],
        "observed_rollouts": observed,
        "reward_mean": float(np.mean([row["reward"] for row in observed])) if observed else None,
        "trainable_hash_before": before_hash,
        "trainable_hash_after": after_hash,
        "parameter_update_observed": before_hash != after_hash,
        "finite_metrics": finite_metrics,
        "trainer_metrics": output.metrics,
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "final_adapter_files": {
            str(path.relative_to(final_dir)): sha256_file(path)
            for path in sorted(final_dir.rglob("*"))
            if path.is_file()
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "claim_scope": "bounded engineering pilot only; not a Tier-1 promotion result",
    }
    atomic_write_json(run_dir / "result.json", result)
    atomic_write_json(
        run_dir / "CHECKPOINT_MANIFEST.json",
        {
            "run_id": config["experiment_id"],
            "experiment_id": config["experiment_id"],
            "protocol_id": optional_protocol,
            "parent_tier1_protocol": parent_protocol,
            "seed": seed,
            "method": config["method"],
            "model_hash": backend["student_manifest_hash"],
            "teacher_hash": None,
            "data_hash": development["row_file_hash"],
            "config_hash": sha256_file(config_path),
            "global_step": int(output.global_step),
            "planned_steps": int(config["max_steps"]),
            "latest_valid_checkpoint": str(final_dir),
            "best_checkpoint": None,
            "final_checkpoint": str(final_dir),
            "state": "COMPLETE",
            "last_heartbeat": result["created_at"],
            "gpu_hours_accumulated": elapsed / 3600,
            "resume_count": 0,
        },
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
