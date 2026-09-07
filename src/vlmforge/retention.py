from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, cast

import yaml

from vlmforge.io import append_jsonl, atomic_write_json, sha256_file
from vlmforge.paths import heavy_root
from vlmforge.training import (
    _locked_model_paths,
    _manifest_files,
    _parse,
    _processor,
    _require_cuda,
    _set_seed,
)


def _config(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))


def _text_inputs(processor: Any, question: str, answer: str | None = None) -> dict[str, Any]:
    messages = [{"role": "user", "content": question}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return cast(
        dict[str, Any],
        processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=answer is None,
            return_dict=True,
            return_tensors="pt",
        ),
    )


def _evaluate(
    model: Any, processor: Any, examples: list[list[str]], raw_path: Path
) -> dict[str, Any]:
    import torch

    if raw_path.exists():
        raise FileExistsError(f"Retention raw predictions are immutable: {raw_path}")
    correct = 0
    model.eval()
    for index, (question, answer) in enumerate(examples):
        inputs = _text_inputs(processor, question)
        inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
        prompt_length = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=12)
        token_ids = output[0, prompt_length:].detach().cpu().tolist()
        raw_output = processor.decode(token_ids, skip_special_tokens=True)
        parsed = _parse(raw_output)
        expected = _parse(answer)
        is_correct = parsed == expected
        correct += int(is_correct)
        append_jsonl(
            raw_path,
            {
                "index": index,
                "question": question,
                "ground_truth": expected,
                "raw_output": raw_output,
                "parsed_answer": parsed,
                "correct": is_correct,
                "output_token_ids": token_ids,
                "evidence_class": "MEASURED",
            },
        )
    return {
        "examples": len(examples),
        "correct": correct,
        "accuracy": correct / len(examples),
        "raw_predictions_sha256": sha256_file(raw_path),
    }


def _load_adapter(base_path: Path, adapter_path: Path, trainable: bool) -> Any:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    base = AutoModelForImageTextToText.from_pretrained(
        base_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    return PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)


def _train_variant(
    name: str,
    config: dict[str, Any],
    processor: Any,
    base_path: Path,
    source_adapter: Path,
    anchor_adapter: Path,
    output_dir: Path,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional

    current = _load_adapter(base_path, source_adapter, trainable=True)
    anchor = _load_adapter(base_path, anchor_adapter, trainable=False)
    current.train()
    current.config.use_cache = False
    anchor.eval()
    trainable = [parameter for parameter in current.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    before = [parameter.detach().float().cpu().clone() for parameter in trainable]
    losses: list[dict[str, float]] = []
    for step in range(config["steps"]):
        question, answer = config["train_examples"][step % len(config["train_examples"])]
        prompt = _text_inputs(processor, question)
        full = _text_inputs(processor, question, answer)
        prompt_length = prompt["input_ids"].shape[1]
        full = {key: value.to("cuda:0") for key, value in full.items()}
        optimizer.zero_grad(set_to_none=True)
        current_logits = current(**full, use_cache=False).logits.float()
        with torch.no_grad():
            anchor_logits = anchor(**full, use_cache=False).logits.float()
        start = max(0, prompt_length - 1)
        targets = full["input_ids"][:, prompt_length:]
        predicted = current_logits[:, start:-1, :]
        reference = anchor_logits[:, start:-1, :]
        ce = functional.cross_entropy(
            predicted.reshape(-1, predicted.size(-1)), targets.reshape(-1)
        )
        temperature = float(config["temperature"])
        kl = functional.kl_div(
            functional.log_softmax(predicted / temperature, dim=-1),
            functional.softmax(reference / temperature, dim=-1),
            reduction="batchmean",
        ) * (temperature**2)
        if name == "R1_text_replay":
            loss = ce
        elif name == "R2_KL_anchor":
            loss = kl
        elif name == "R3_replay_plus_KL":
            loss = ce + float(config["kl_weight"]) * kl
        else:
            raise ValueError(name)
        loss.backward()  # type: ignore[no-untyped-call]
        gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 10.0)
        optimizer.step()
        values = {
            "loss": float(loss.detach()),
            "ce": float(ce.detach()),
            "kl": float(kl.detach()),
            "grad_norm": float(gradient_norm),
        }
        if not all(math.isfinite(value) for value in values.values()):
            raise RuntimeError(f"Non-finite retention values: {values}")
        losses.append(values)
    update_norm = math.sqrt(
        sum(
            float(((parameter.detach().float().cpu() - initial) ** 2).sum())
            for parameter, initial in zip(trainable, before, strict=True)
        )
    )
    if update_norm <= 0:
        raise RuntimeError(f"{name} produced no parameter update")
    variant_dir = output_dir / name
    current.save_pretrained(variant_dir / "final_adapter")
    evaluation = _evaluate(
        current,
        processor,
        config["evaluation_examples"],
        variant_dir / "raw_predictions.jsonl",
    )
    result = {
        "evidence_class": "MEASURED",
        "variant": name,
        "losses": losses,
        "parameter_update_norm": update_norm,
        "evaluation": evaluation,
        "adapter_hashes": _manifest_files(variant_dir / "final_adapter"),
    }
    atomic_write_json(variant_dir / "result.json", result)
    del optimizer, anchor, current
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run(config_path: Path) -> dict[str, Any]:
    import torch

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    base_path, _ = _locked_model_paths()
    processor = _processor(base_path, 50176)
    source_adapter = heavy_root() / "runs" / config["source_adapter_run_id"] / "final_adapter"
    anchor_adapter = heavy_root() / "runs" / config["anchor_adapter_run_id"] / "final_adapter"
    output_dir = heavy_root() / "runs" / config["experiment_id"]
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    baseline = _load_adapter(base_path, source_adapter, trainable=False)
    r0 = {
        "evidence_class": "MEASURED",
        "variant": "R0_no_retention",
        "evaluation": _evaluate(
            baseline,
            processor,
            config["evaluation_examples"],
            output_dir / "R0_no_retention/raw_predictions.jsonl",
        ),
        "source_adapter_hash": sha256_file(source_adapter / "adapter_model.safetensors"),
    }
    atomic_write_json(output_dir / "R0_no_retention/result.json", r0)
    del baseline
    gc.collect()
    torch.cuda.empty_cache()
    variants: dict[str, dict[str, Any]] = {"R0_no_retention": r0}
    for name in ["R1_text_replay", "R2_KL_anchor", "R3_replay_plus_KL"]:
        variants[name] = _train_variant(
            name, config, processor, base_path, source_adapter, anchor_adapter, output_dir
        )
    candidates = ["R1_text_replay", "R2_KL_anchor", "R3_replay_plus_KL"]
    simplicity = {name: index for index, name in enumerate(candidates)}
    selected = max(
        candidates,
        key=lambda name: (
            variants[name]["evaluation"]["accuracy"],
            -variants[name]["losses"][-1]["kl"],
            -simplicity[name],
        ),
    )
    elapsed = time.perf_counter() - started
    result = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "development_proxy_only": True,
        "not_MMLU_or_ARC_evidence": True,
        "variants": variants,
        "selected_retention": selected,
        "selection_rule": config["selection_tie_break"],
        "selected_adapter": str(output_dir / selected / "final_adapter"),
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "config_sha256": sha256_file(config_path),
        "protected_data_used": False,
    }
    atomic_write_json(output_dir / "result.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
