from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml
from PIL import Image

from vlmforge.io import append_jsonl, atomic_write_json, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.training import (
    _backend,
    _evaluate_model,
    _frame,
    _locked_model_paths,
    _manifest_files,
    _processor,
    _quantized_teacher,
    _require_cuda,
    _set_seed,
    _trainable_hash,
    _write_recovery_manifest,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _config(path: Path) -> dict[str, Any]:
    result = cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))
    result["__config_path__"] = str(path.resolve())
    return result


def _selected_frame(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    candidates = _frame(config["dataset_role"], config["candidate_examples"])
    predictions_path = repo_root() / config.get(
        "gate_predictions_path", "artifacts/gate/gate_predictions.csv"
    )
    predictions = pd.read_csv(predictions_path)
    merged = candidates.merge(predictions, on=["example_id", "task_family"], how="inner")
    if len(merged) != len(candidates):
        raise RuntimeError("Gate predictions do not cover the candidate development frame")
    gate_column = config["gate_column"]
    if config["gate_mode"] in {"oracle_boolean", "deployable_boolean"}:
        mask = merged[gate_column].astype(bool)
        threshold: float | bool = True
    elif config["gate_mode"] == "deployable_top_fraction":
        quantile = 1.0 - float(config["selection_fraction"])
        threshold = float(merged[gate_column].quantile(quantile))
        mask = merged[gate_column] >= threshold
    else:
        raise ValueError(config["gate_mode"])
    selected = merged[mask].sort_values([gate_column, "example_id"], ascending=[False, True])
    if selected.empty:
        raise RuntimeError(f"Gate {gate_column} selected no examples")
    selection = {
        "candidate_examples": len(merged),
        "selected_examples": len(selected),
        "selection_rate": len(selected) / len(merged),
        "gate_column": gate_column,
        "gate_mode": config["gate_mode"],
        "threshold": threshold,
        "selected_example_ids": selected.example_id.tolist(),
        "ground_truth_used_at_gating": config["gate_mode"] == "oracle_boolean",
    }
    return selected, selection


def train_gated(config_path: Path) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional
    from datasets import Dataset  # type: ignore[import-untyped]
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    from trl.trainer.distillation_config import DistillationConfig
    from trl.trainer.distillation_trainer import DistillationTrainer

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    selected, selection = _selected_frame(config)
    images = [Image.open(str(path)).convert("RGB") for path in selected.image_path]
    prompts = [
        [
            {
                "role": "user",
                "content": str(question) + config.get("answer_instruction", ""),
            }
        ]
        for question in selected.question
    ]
    dataset = Dataset.from_dict(
        {"prompt": prompts, "image": images, "example_id": selected.example_id.tolist()}
    )
    student_path, teacher_path = _locked_model_paths()
    processor = _processor(student_path, config["image_max_pixels"])
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    initial_adapter = heavy_root() / "runs" / config["initial_adapter_run_id"] / "final_adapter"
    student = PeftModel.from_pretrained(base, initial_adapter, is_trainable=True)
    teacher = _quantized_teacher(teacher_path)
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    rollout_path = run_dir / "rollouts.jsonl"
    if rollout_path.exists():
        raise FileExistsError(f"Gated rollout evidence is immutable: {rollout_path}")
    backend = _backend()
    replay_losses: list[float] = []
    replay_input_tokens: list[int] = []
    replay_supervised_tokens: list[int] = []
    replay_examples = config.get("retention_examples", [])
    retention_strategy = config.get("retention_strategy")
    if retention_strategy not in {None, "R1_text_replay"}:
        raise ValueError(f"Unsupported inline retention strategy: {retention_strategy}")
    if retention_strategy and not replay_examples:
        raise RuntimeError("Inline retention requires predeclared replay examples")

    def replay_loss(model: Any, replay_index: int) -> tuple[Any, int, int]:
        question, answer = replay_examples[replay_index % len(replay_examples)]
        prompt_messages = [{"role": "user", "content": question}]
        full_messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        prompt = processor.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        full = processor.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        prompt_length = prompt["input_ids"].shape[1]
        full = {key: value.to("cuda:0") for key, value in full.items()}
        logits = model(**full, use_cache=False).logits.float()
        start = max(0, prompt_length - 1)
        targets = full["input_ids"][:, prompt_length:]
        predicted = logits[:, start:-1, :]
        loss = functional.cross_entropy(
            predicted.reshape(-1, predicted.size(-1)), targets.reshape(-1)
        )
        return loss, int(full["input_ids"].numel()), int(targets.numel())

    class GatedProvenanceTrainer(DistillationTrainer):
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
                        "gate": selection,
                        "training_step_interval": 1,
                    },
                )
            return generated

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            output = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            if retention_strategy is None:
                return output
            distillation_loss, model_outputs = output if return_outputs else (output, None)
            retention_loss, input_tokens, supervised_tokens = replay_loss(
                model, self.state.global_step
            )
            replay_losses.append(float(retention_loss.detach()))
            replay_input_tokens.append(input_tokens)
            replay_supervised_tokens.append(supervised_tokens)
            combined = distillation_loss + float(config["retention_weight"]) * retention_loss
            return (combined, model_outputs) if return_outputs else combined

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
    trainer = GatedProvenanceTrainer(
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
        config["method"],
        config["seed"],
        answer_instruction=config.get("diagnostic_answer_instruction", ""),
    )
    elapsed = time.perf_counter() - started
    finite_losses = [
        float(record["loss"])
        for record in trainer.state.log_history
        if "loss" in record and math.isfinite(float(record["loss"]))
    ]
    records = [json.loads(line) for line in rollout_path.read_text(encoding="utf-8").splitlines()]
    policy_steps = sorted({int(record["policy_step"]) for record in records})
    policy_hashes = {record["student_checkpoint_hash"] for record in records}
    if not finite_losses or trainer.state.global_step != config["max_steps"]:
        raise RuntimeError("Gated OPD failed to complete with finite loss")
    if policy_steps != list(range(config["max_steps"])) or len(policy_hashes) < config["max_steps"]:
        raise RuntimeError("Gated current-policy refresh proof failed")
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "method": config["method"],
        "oracle_diagnostic_only": bool(config.get("oracle_diagnostic_only", False)),
        "deployable_gate": config["gate_mode"] != "oracle_boolean",
        "strict_on_policy_rollouts": True,
        "gate_refresh_contract": "development_features_fixed_for_bounded_development_pilot",
        "seed": config["seed"],
        "global_step": trainer.state.global_step,
        "finite_losses": finite_losses,
        "metrics": {
            key: float(value)
            for key, value in train_output.metrics.items()
            if isinstance(value, int | float)
        },
        "selection": selection,
        "retention_strategy": retention_strategy,
        "retention_weight": config.get("retention_weight"),
        "retention_losses": replay_losses,
        "retention_input_tokens": sum(replay_input_tokens),
        "retention_supervised_tokens": sum(replay_supervised_tokens),
        "retention_shares_optimizer_steps": retention_strategy is not None,
        "rollout_policy_steps": policy_steps,
        "distinct_policy_hashes": len(policy_hashes),
        "rollouts_sha256": sha256_file(rollout_path),
        "teacher_calls": len(records),
        "teacher_tokens": sum(len(record["completion_token_ids"]) for record in records),
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "adapter_hashes": _manifest_files(final_dir),
        "config_sha256": sha256_file(config_path),
        "protected_data_used": False,
        "diagnostic_evaluation": diagnostic,
    }
    atomic_write_json(run_dir / "result.json", result)
    checkpoints = sorted(run_dir.glob("checkpoint-*"))
    latest = str(checkpoints[-1]) if checkpoints else None
    _write_recovery_manifest(
        run_dir, config, "COMPLETE", trainer.state.global_step, latest, elapsed / 3600
    )
    del trainer, teacher, student, base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(train_gated(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
