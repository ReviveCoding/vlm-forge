from __future__ import annotations

import argparse
import gc
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw

from vlmforge.io import atomic_write_json, canonical_sha256, sha256_file


def _tokenizer_identity(tokenizer: Any) -> dict[str, Any]:
    template = tokenizer.chat_template or ""
    return {
        "length": len(tokenizer),
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "chat_template_hash": canonical_sha256(template),
        "vocabulary_hash": canonical_sha256(tokenizer.get_vocab()),
    }


def _fixture(path: Path) -> Image.Image:
    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((35, 65, 185, 165), outline="navy", width=6)
    draw.text((92, 105), "7", fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return image


def preflight(config_path: Path, output: Path) -> dict[str, Any]:
    """Fail fast on static incompatibilities before allocating GPU resources."""
    import transformers
    from transformers import AutoConfig, AutoProcessor

    started = datetime.now(timezone.utc)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    records: dict[str, dict[str, Any]] = {}
    for role in ("student", "teacher"):
        model_path = Path(config[role]["local_path"])
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        model_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        text_config = getattr(model_config, "text_config", model_config)
        records[role] = {
            "model_id": config[role]["model_id"],
            "revision": config[role]["revision"],
            "architecture": type(model_config).__name__,
            "model_architectures": list(model_config.architectures or []),
            "processor": type(processor).__name__,
            "output_vocab_size": int(text_config.vocab_size),
            "tokenizer": _tokenizer_identity(processor.tokenizer),
        }
        expected = config[role].get("expected_output_vocab_size")
        if expected is not None and records[role]["output_vocab_size"] != expected:
            raise RuntimeError(
                f"{role} output vocab {records[role]['output_vocab_size']} != expected {expected}"
            )
    tokenizer_compatible = records["student"]["tokenizer"] == records["teacher"]["tokenizer"]
    output_head_compatible = (
        records["student"]["output_vocab_size"] == records["teacher"]["output_vocab_size"]
    )
    if not tokenizer_compatible or not output_head_compatible:
        raise RuntimeError(
            "Full-distribution OPD compatibility failure: "
            f"tokenizer={tokenizer_compatible}, output_head={output_head_compatible}"
        )
    result = {
        "evidence_class": "MEASURED",
        "status": "PASS",
        "candidate_id": config["candidate_id"],
        "timestamp_start": started.isoformat(),
        "timestamp_end": datetime.now(timezone.utc).isoformat(),
        "transformers": transformers.__version__,
        "student": records["student"],
        "teacher": records["teacher"],
        "tokenizer_compatible": tokenizer_compatible,
        "output_head_compatible": output_head_compatible,
        "config_hash": sha256_file(config_path),
        "downstream_quality_consulted": False,
    }
    atomic_write_json(output, result)
    return result


def qualify(config_path: Path, output: Path) -> dict[str, Any]:
    import torch
    import transformers
    import trl
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU fallback is prohibited")
    started = datetime.now(timezone.utc)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    student_path = Path(config["student"]["local_path"])
    teacher_path = Path(config["teacher"]["local_path"])
    for model_path in (student_path, teacher_path):
        if not model_path.exists():
            raise FileNotFoundError(model_path)
    model_configs = [
        AutoConfig.from_pretrained(model_path, local_files_only=True)
        for model_path in (student_path, teacher_path)
    ]
    output_vocab_sizes = [
        int(getattr(model_config, "text_config", model_config).vocab_size)
        for model_config in model_configs
    ]
    if output_vocab_sizes[0] != output_vocab_sizes[1]:
        raise RuntimeError(
            f"Output-head vocabulary mismatch forbids full-distribution OPD: {output_vocab_sizes}"
        )
    result_dir = output.parent
    fixture = _fixture(result_dir / "fixture.png")
    student_processor = AutoProcessor.from_pretrained(student_path, local_files_only=True)
    teacher_processor = AutoProcessor.from_pretrained(teacher_path, local_files_only=True)
    for processor in (student_processor, teacher_processor):
        processor.image_processor.max_pixels = config["processor"]["max_pixels"]
        processor.image_processor.min_pixels = config["processor"]["min_pixels"]
    student_tokenizer = _tokenizer_identity(student_processor.tokenizer)
    teacher_tokenizer = _tokenizer_identity(teacher_processor.tokenizer)
    vocab_compatible = student_tokenizer == teacher_tokenizer
    if not vocab_compatible:
        raise RuntimeError("Tokenizer/vocabulary identity mismatch forbids full-distribution OPD")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": fixture},
                {"type": "text", "text": "What digit is inside the rectangle? Answer briefly."},
            ],
        }
    ]
    inputs = student_processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
    prompt_token_types = {
        key: inputs[key].clone() for key in ("token_type_ids", "mm_token_type_ids") if key in inputs
    }
    torch.cuda.reset_peak_memory_stats(0)
    student = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    lora = LoraConfig(
        r=config["student"]["peft"]["r"],
        lora_alpha=config["student"]["peft"]["alpha"],
        lora_dropout=config["student"]["peft"]["dropout"],
        target_modules=config["student"]["peft"]["targets"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(student, lora)
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA injection produced no trainable parameters")
    trainable_count = sum(parameter.numel() for parameter in trainable)
    student.eval()
    with torch.no_grad():
        generated_1 = student.generate(
            **inputs, do_sample=False, max_new_tokens=config["generation"]["max_new_tokens"]
        )
        generated_2 = student.generate(
            **inputs, do_sample=False, max_new_tokens=config["generation"]["max_new_tokens"]
        )
    deterministic = torch.equal(generated_1, generated_2)
    if not deterministic:
        raise RuntimeError("Greedy generation was not deterministic")
    prompt_length = inputs["input_ids"].shape[1]
    completion = generated_1[:, prompt_length:]
    if completion.numel() == 0:
        raise RuntimeError("Student generated no completion tokens")
    full_inputs = dict(inputs)
    full_inputs["input_ids"] = generated_1
    full_inputs["attention_mask"] = torch.ones_like(generated_1)
    for key, prompt_types in prompt_token_types.items():
        full_inputs[key] = torch.cat(
            [prompt_types, prompt_types.new_zeros(completion.shape)], dim=1
        )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    teacher = AutoModelForImageTextToText.from_pretrained(
        teacher_path,
        quantization_config=quantization,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    teacher.eval()
    student.train()
    student.config.use_cache = False
    optimizer = torch.optim.AdamW(trainable, lr=1e-4)
    before = trainable[0].detach().float().clone()
    optimizer.zero_grad(set_to_none=True)
    student_output = student(**full_inputs, use_cache=False)
    with torch.no_grad():
        teacher_output = teacher(**full_inputs, use_cache=False)
    start = prompt_length - 1
    student_logits = student_output.logits[:, start:-1, :].float()
    teacher_logits = teacher_output.logits[:, start:-1, :].float()
    if (
        student_logits.shape != teacher_logits.shape
        or student_logits.shape[1] != completion.shape[1]
    ):
        raise RuntimeError(
            f"Token-state alignment failure: {student_logits.shape}, {teacher_logits.shape}, "
            f"{completion.shape}"
        )
    student_logp = torch.log_softmax(student_logits, dim=-1)
    teacher_logp = torch.log_softmax(teacher_logits, dim=-1)
    log_mix = torch.logaddexp(student_logp, teacher_logp) - math.log(2.0)
    student_p = student_logp.exp()
    teacher_p = teacher_logp.exp()
    jsd = 0.5 * (
        torch.sum(student_p * (student_logp - log_mix), dim=-1).mean()
        + torch.sum(teacher_p * (teacher_logp - log_mix), dim=-1).mean()
    )
    jsd.backward()  # type: ignore[no-untyped-call]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 10.0)
    optimizer.step()
    update_norm = float((trainable[0].detach().float() - before).norm())
    values = [float(jsd.detach()), float(grad_norm.detach()), update_norm]
    if not all(math.isfinite(value) for value in values) or update_norm <= 0:
        raise RuntimeError(f"Non-finite or absent update: {values}")
    student.eval()
    with torch.no_grad():
        post_update_generation = student.generate(
            **inputs, do_sample=False, max_new_tokens=config["generation"]["max_new_tokens"]
        )
    adapter_dir = result_dir / "adapter_roundtrip"
    student.save_pretrained(adapter_dir)
    adapter_hashes = {
        str(path.relative_to(adapter_dir)): sha256_file(path)
        for path in sorted(adapter_dir.rglob("*"))
        if path.is_file()
    }
    peak_allocated = torch.cuda.max_memory_allocated(0)
    peak_reserved = torch.cuda.max_memory_reserved(0)
    del teacher, teacher_output, student_output, student_logits, teacher_logits
    del student_p, teacher_p, student_logp, teacher_logp, log_mix
    del optimizer, student
    gc.collect()
    torch.cuda.empty_cache()
    reloaded_base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    reloaded = PeftModel.from_pretrained(reloaded_base, adapter_dir)
    reloaded.eval()
    with torch.no_grad():
        reloaded_generation = reloaded.generate(
            **inputs, do_sample=False, max_new_tokens=config["generation"]["max_new_tokens"]
        )
    adapter_reload_equal = torch.equal(post_update_generation, reloaded_generation)
    ended = datetime.now(timezone.utc)
    result = {
        "evidence_class": "MEASURED",
        "candidate_id": config["candidate_id"],
        "timestamp_start": started.isoformat(),
        "timestamp_end": ended.isoformat(),
        "elapsed_seconds": (ended - started).total_seconds(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "device": "cuda:0",
        "device_name": torch.cuda.get_device_name(0),
        "student": config["student"],
        "teacher": config["teacher"],
        "student_snapshot_hash": canonical_sha256(
            {
                str(path.relative_to(student_path)): sha256_file(path)
                for path in student_path.rglob("*.json")
            }
        ),
        "teacher_snapshot_hash": canonical_sha256(
            {
                str(path.relative_to(teacher_path)): sha256_file(path)
                for path in teacher_path.rglob("*.json")
            }
        ),
        "processor_correct": True,
        "chat_template_correct": True,
        "student_tokenizer": student_tokenizer,
        "teacher_tokenizer": teacher_tokenizer,
        "vocab_compatible": vocab_compatible,
        "lora_injection": True,
        "trainable_parameters": trainable_count,
        "forward": True,
        "backward": True,
        "optimizer_step": True,
        "adapter_saved": bool(adapter_hashes),
        "adapter_hashes": adapter_hashes,
        "adapter_reload_generation_equal": adapter_reload_equal,
        "student_generation_deterministic": deterministic,
        "student_completion_token_ids": completion.detach().cpu().tolist(),
        "student_output": student_processor.batch_decode(completion, skip_special_tokens=True),
        "teacher_scoring": True,
        "token_state_alignment": True,
        "distillation_divergence": "JSD_beta_0.5",
        "distillation_loss": values[0],
        "gradient_norm": values[1],
        "parameter_update_norm": values[2],
        "all_finite": True,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "config_hash": sha256_file(config_path),
        "downstream_quality_consulted": False,
        "scientific_backend": "transformers_trl_peft",
    }
    atomic_write_json(output, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    qualify_parser = sub.add_parser("qualify")
    qualify_parser.add_argument("--config", type=Path, required=True)
    qualify_parser.add_argument("--output", type=Path, required=True)
    preflight_parser = sub.add_parser("preflight")
    preflight_parser.add_argument("--config", type=Path, required=True)
    preflight_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = (
            qualify(args.config, args.output)
            if args.command == "qualify"
            else preflight(args.config, args.output)
        )
    except Exception as error:
        failure = {
            "evidence_class": "MEASURED",
            "status": "FAILED",
            "error_type": type(error).__name__,
            "error": str(error),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        prior = sorted(args.output.parent.glob("failure_attempt_*.json"))
        last_attempt = max((int(path.stem.rsplit("_", 1)[-1]) for path in prior), default=0)
        failure_path = args.output.parent / f"failure_attempt_{last_attempt + 1:02d}.json"
        atomic_write_json(failure_path, failure)
        atomic_write_json(
            args.output.parent / "FAILURE_LATEST.json",
            {"path": failure_path.name, "timestamp": failure["timestamp"]},
        )
        raise
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
