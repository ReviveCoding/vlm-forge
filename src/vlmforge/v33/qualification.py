from __future__ import annotations

import gc
import importlib.metadata
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from vlmforge.backend import qualify
from vlmforge.io import append_jsonl, sha256_file
from vlmforge.v32.eval_contract import _max_abs_difference, _synthetic_cpu_gpu_parity, score_options
from vlmforge.v32.stochastic import STUDENT_PATH, _jsd, _set_seed
from vlmforge.v33.control import (
    ART,
    ROOT,
    checkpoint,
    heavy,
    identity,
    now,
    read,
    require,
    storage,
    write_once,
)


def evaluator(directory: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    contract = yaml.safe_load((ROOT / "research/v3.3/EVAL_CONTRACT.yaml").read_text())
    fixtures = read(ROOT / contract["fixtures"])
    if fixtures["contains_v3_1_protected_outputs"] is not False:
        raise RuntimeError("Protected fixtures forbidden")
    processor = AutoProcessor.from_pretrained(STUDENT_PATH, local_files_only=True)  # type: ignore[no-untyped-call]
    model: Any = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH, dtype=torch.float32, device_map={"": 0}, local_files_only=True
    )
    model.eval()
    records = []
    for f in fixtures["fixtures"]:
        args = (model, processor, f["question"], f["options"], contract["labels"])
        original = score_options(*args, batch_size=4)
        repeat = score_options(*args, batch_size=4)
        singleton = score_options(*args, batch_size=1)
        reverse = score_options(
            model, processor, f["question"], list(reversed(f["options"])), contract["labels"], 4
        )
        scores = [
            s
            for item in [original, repeat, singleton, reverse]
            for s in item["normalized_option_scores"]
        ]
        record = {
            **identity(),
            "fixture_id": f["fixture_id"],
            "original": original,
            "repeat": repeat,
            "singleton": singleton,
            "reverse": reverse,
            "repeat_drift": _max_abs_difference(
                original["normalized_option_scores"], repeat["normalized_option_scores"]
            ),
            "batch_drift": _max_abs_difference(
                original["normalized_option_scores"], singleton["normalized_option_scores"]
            ),
            "correct": original["prediction_index"] == f["correct_index"],
            "reverse_correct": reverse["prediction_index"] == 3 - f["correct_index"],
            "semantic_agreement": original["prediction_index"] == 3 - reverse["prediction_index"],
            "finite": all(math.isfinite(s) for s in scores),
            "parser_calls": 0,
            "answer_key_passed_to_scorer": False,
        }
        append_jsonl(directory / "eval_raw.jsonl", record)
        records.append(record)
    parity = _synthetic_cpu_gpu_parity()
    checks = {
        "repeat": max(r["repeat_drift"] for r in records) <= contract["repeat_tolerance"],
        "batch": max(r["batch_drift"] for r in records) <= contract["batch_tolerance"],
        "accuracy": sum(r["correct"] + r["reverse_correct"] for r in records) / 8 >= 0.75,
        "choice_order": sum(r["semantic_agreement"] for r in records) / 4 >= 0.75,
        "finite": all(r["finite"] for r in records),
        "kernel_parity": parity["maximum_absolute_difference"] <= 1e-6,
        "parser_independent": True,
        "no_answer_key_argument": True,
    }
    result = {
        "checks": checks,
        "parity": parity,
        "records": records,
        "raw_sha256": sha256_file(directory / "eval_raw.jsonl"),
        "scope": "synthetic_development_fixtures_not_absolute_benchmark_capability",
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def qlora(directory: Path) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

    from vlmforge.v32.stochastic import _processor, _prompt, _rollout, _trainable_hash

    model: Any = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(  # type: ignore[no-untyped-call]
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        ),
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)  # type: ignore[no-untyped-call]
    model = get_peft_model(
        model,
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    processor = _processor(50176)
    from types import SimpleNamespace

    row = SimpleNamespace(
        image_path=str(directory / "lora/fixture.png"),
        question="What digit is inside the rectangle?",
    )
    inputs = _prompt(processor, row)
    before = _trainable_hash(model)
    completion, full = _rollout(model, inputs, 8)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4)
    output = model(**full, use_cache=False).logits[:, inputs["input_ids"].shape[1] - 1 : -1].float()
    loss = torch.nn.functional.cross_entropy(
        output.reshape(-1, output.shape[-1]), completion.clone().reshape(-1)
    )
    loss.backward()  # type: ignore[no-untyped-call]
    norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
    optimizer.step()
    after = _trainable_hash(model)
    result = {
        "nf4_qlora_forward_backward_update": before != after and norm > 0,
        "loss": float(loss.detach()),
        "gradient_norm": norm,
        "before_hash": before,
        "after_hash": after,
        "scope": "disposable_engineering_fixture_not_scientific_training",
    }
    del model, optimizer, output, loss, parameters
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    import torch

    require("V33-CP00")
    storage()
    if not torch.cuda.is_available() or not os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH"):
        raise RuntimeError("Reviewed GPU wrapper and CUDA required; no CPU fallback")
    torch.cuda.init()  # type: ignore[no-untyped-call]
    _set_seed(33033)
    attempts = heavy() / "qualification"
    directory = attempts / f"attempt_{len(list(attempts.glob('attempt_*'))) + 1:02d}"
    directory.mkdir(parents=True)
    start = now()
    write_once(
        directory / "START.json",
        {
            **identity(),
            "timestamp": start,
            "command": sys.argv,
            "telemetry": os.environ["VLMFORGE_GPU_TELEMETRY_PATH"],
            "source_sha256": sha256_file(Path(__file__)),
            "status": "RUNNING",
        },
    )
    try:
        manifests = {}
        for kind in ["student", "teacher"]:
            manifest = read(ROOT / f"artifacts/backend/qwen3_vl/{kind}_manifest.json")
            for name, item in manifest["files"].items():
                if sha256_file(Path(manifest["directory"]) / name) != item["sha256"]:
                    raise RuntimeError(f"{kind} model identity mismatch: {name}")
            manifests[kind] = manifest
        versions = {
            name: importlib.metadata.version(name)
            for name in ["torch", "transformers", "trl", "peft", "bitsandbytes"]
        }
        licenses = {
            name: importlib.metadata.metadata(name)["License"]
            for name in ["transformers", "trl", "peft"]
        }
        ev = evaluator(directory)
        write_once(directory / "evaluator.json", {**identity(), **ev})
        backend = qualify(ROOT / "configs/v3.3/backend.yaml", directory / "lora/result.json")
        gc.collect()
        torch.cuda.empty_cache()
        quantized = qlora(directory)
        a = torch.tensor([[0.2, -0.1, 0.6]], device="cuda:0", requires_grad=True)
        b = torch.tensor([[0.4, 0.8, -0.2]], device="cuda:0")
        jsd = _jsd(a, b, 0.5)
        kl = torch.nn.functional.kl_div(
            torch.log_softmax(a, -1), torch.softmax(b, -1), reduction="batchmean"
        )
        (jsd + kl).backward()
        checks = {
            **ev["checks"],
            **{
                key: backend[key]
                for key in [
                    "vocab_compatible",
                    "token_state_alignment",
                    "forward",
                    "backward",
                    "optimizer_step",
                    "adapter_reload_generation_equal",
                    "all_finite",
                ]
            },
            "qlora": quantized["nf4_qlora_forward_backward_update"],
            "jsd_kl_finite_gradient": a.grad is not None and bool(torch.isfinite(a.grad).all()),
            "vram_below_physical": backend["peak_reserved_bytes"]
            < torch.cuda.get_device_properties(0).total_memory,
        }
        result = {
            **identity(),
            "evidence_class": "MEASURED",
            "timestamp_start": start,
            "timestamp_end": now(),
            "checks": checks,
            "backend": backend,
            "qlora": quantized,
            "evaluator": ev,
            "versions": versions,
            "code_license_metadata": licenses,
            "model_manifests": manifests,
            "telemetry": os.environ["VLMFORGE_GPU_TELEMETRY_PATH"],
            "scientific_training_performed": False,
            "protected_data_accessed": False,
            "status": "PASS" if all(checks.values()) else "FAILED",
        }
        output = ART / "qualification" / f"{directory.name}.json"
        write_once(output, result)
        write_once(directory / "END.json", {"timestamp": now(), "status": result["status"]})
        if not all(checks.values()):
            raise RuntimeError(f"Backend/evaluator qualification failed: {checks}")
        checkpoint(
            "V33-CP01_BACKEND_EVAL_REQUALIFIED",
            "PASS",
            "Requalified pinned Qwen3-VL backend, disposable LoRA/QLoRA updates and "
            "conditional option-likelihood development fixtures.",
            [
                output,
                ROOT / "configs/v3.3/backend.yaml",
                ROOT / "research/v3.3/EVAL_CONTRACT.yaml",
                ROOT / "data/manifests/v3.3/LICENSE_LEDGER.yaml",
            ],
        )
        print(json.dumps({"status": "PASS", "checks": checks, "output": str(output)}))
    except Exception as error:
        write_once(
            directory / "FAILURE.json",
            {
                **identity(),
                "timestamp": now(),
                "exception": type(error).__name__,
                "message": str(error),
            },
        )
        raise


if __name__ == "__main__":
    main()
