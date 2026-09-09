from __future__ import annotations

import gc
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageDraw

from vlmforge.backend import qualify
from vlmforge.io import canonical_sha256, sha256_file
from vlmforge.v32.stochastic import _processor, _set_seed, _trainable_hash
from vlmforge.v32.utility import _answer_inputs, _ground_truth_loss
from vlmforge.v34.control import (
    ART,
    ROOT,
    checkpoint,
    heavy,
    identity,
    now,
    require,
    storage,
    verify_context,
    write_once,
)

STUDENT = Path("/home/bjw-0/vlm-forge-heavy/models/Qwen3-VL-2B-Instruct-89644892")
TEACHER = Path("/home/bjw-0/vlm-forge-heavy/models/Qwen3-VL-4B-Instruct-ebb281ec")


def snapshot_manifest(path: Path) -> dict[str, Any]:
    files = {
        str(item.relative_to(path)): {"sha256": sha256_file(item), "bytes": item.stat().st_size}
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }
    return {
        "directory": str(path),
        "files": files,
        "manifest_sha256": canonical_sha256(files),
        "total_bytes": sum(item["bytes"] for item in files.values()),
    }


def make_local_fixtures(directory: Path) -> list[Any]:
    rows: list[Any] = []
    fixture_dir = directory / "h_local_fixture"
    fixture_dir.mkdir(parents=True)
    for index in range(9):
        image = Image.new("RGB", (224, 224), "white")
        draw = ImageDraw.Draw(image)
        x = 24 + index * 3
        draw.rectangle((x, 45, 198 - index * 2, 180), outline="navy", width=4)
        digit = str((index * 3 + 2) % 10)
        draw.text((102, 105), digit, fill="black")
        path = fixture_dir / f"digit_{index:02d}.png"
        image.save(path)
        rows.append(
            SimpleNamespace(
                example_id=f"cp01-digit-{index:02d}",
                image_path=str(path),
                question="What single digit is centered inside the outlined rectangle?",
                answer=digit,
                task_family="ocr_digit_fixture",
            )
        )
    return rows


def hlocal_normalization_qualification(directory: Path) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    rows = make_local_fixtures(directory)
    processor = _processor(50176)
    model: Any = AutoModelForImageTextToText.from_pretrained(
        STUDENT,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.eval()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise RuntimeError("Qualification requires FP32 trainable LoRA parameters")
    base = [parameter.detach().clone() for parameter in parameters]
    before_hash = _trainable_hash(model)

    def evaluate(active_model: Any, neighbors: list[Any]) -> list[float]:
        values: list[float] = []
        with torch.no_grad():
            for row in neighbors:
                inputs, answer, prompt_length = _answer_inputs(processor, row)
                loss = _ground_truth_loss(active_model, inputs, answer, prompt_length)
                values.append(float(loss.detach()))
                del inputs, answer, loss
        return values

    pre = evaluate(model, rows[1:])
    for parameter in parameters:
        parameter.grad = None
    inputs, answer, prompt_length = _answer_inputs(processor, rows[0])
    source_loss = _ground_truth_loss(model, inputs, answer, prompt_length)
    source_loss.backward()
    squared = torch.zeros((), device="cuda:0", dtype=torch.float64)
    for parameter in parameters:
        if parameter.grad is not None:
            squared += parameter.grad.detach().double().square().sum()
    gradient_norm = float(squared.sqrt())
    requested_eta = 0.01
    if not math.isfinite(gradient_norm) or gradient_norm <= 0:
        raise RuntimeError(f"Invalid normalization gradient norm: {gradient_norm}")
    with torch.no_grad():
        for parameter in parameters:
            if parameter.grad is not None:
                parameter.add_(parameter.grad, alpha=-requested_eta / gradient_norm)
    achieved_squared = torch.zeros((), device="cuda:0", dtype=torch.float64)
    for parameter, original in zip(parameters, base, strict=True):
        achieved_squared += (parameter.detach().double() - original.double()).square().sum()
    achieved = float(achieved_squared.sqrt())
    relative_error = abs(achieved - requested_eta) / requested_eta
    post = evaluate(model, rows[1:])
    perturbed_hash = _trainable_hash(model)
    with torch.no_grad():
        for parameter, original in zip(parameters, base, strict=True):
            parameter.copy_(original)
    restored_hash = _trainable_hash(model)
    result = {
        "scope": "disposable_outcome_blind_ocr_fixture_not_scientific_measurement",
        "task_family": "ocr_digit_fixture",
        "neighbors": 8,
        "same_task_neighbors": 8,
        "cross_task_fallback": False,
        "requested_eta": requested_eta,
        "achieved_eta": achieved,
        "relative_error": relative_error,
        "tolerance": 0.01,
        "gradient_norm": gradient_norm,
        "source_loss": float(source_loss.detach()),
        "pre_neighbor_losses": pre,
        "post_neighbor_losses": post,
        "utility": sum(a - b for a, b in zip(pre, post, strict=True)) / len(pre),
        "all_finite": all(math.isfinite(value) for value in [*pre, *post, achieved]),
        "base_hash": before_hash,
        "perturbed_hash": perturbed_hash,
        "restored_hash": restored_hash,
        "restoration_exact": before_hash == restored_hash and before_hash != perturbed_hash,
        "adapter_dtype": "float32",
        "status": "PASS"
        if relative_error <= 0.01
        and before_hash == restored_hash
        and before_hash != perturbed_hash
        and all(math.isfinite(value) for value in [*pre, *post, achieved])
        else "FAILED",
    }
    del model, parameters, base, inputs, answer, source_loss
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    import torch

    verify_context()
    require("V34-CP00_HISTORICAL_LINEAGE_VALID")
    telemetry = os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH")
    if not telemetry or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU through the reviewed wrapper is required")
    torch.cuda.set_device(0)
    _set_seed(34001)
    attempts = heavy() / "qualification"
    directory = attempts / f"gpu_attempt_{len(list(attempts.glob('gpu_attempt_*'))) + 1:02d}"
    directory.mkdir(parents=True)
    started = time.perf_counter()
    write_once(
        directory / "START.json",
        {
            **identity(),
            "timestamp": now(),
            "status": "RUNNING",
            "command": sys.argv,
            "telemetry": telemetry,
            "source_sha256": sha256_file(Path(__file__)),
            **storage(),
        },
    )
    try:
        manifests = {"student": snapshot_manifest(STUDENT), "teacher": snapshot_manifest(TEACHER)}
        backend = qualify(ROOT / "configs/v3.4/backend.yaml", directory / "backend.json")
        gc.collect()
        torch.cuda.empty_cache()
        local = hlocal_normalization_qualification(directory)
        versions = {
            name: importlib.metadata.version(name)
            for name in [
                "torch",
                "transformers",
                "trl",
                "peft",
                "bitsandbytes",
                "qwen-vl-utils",
            ]
        }
        checks = {
            key: bool(backend[key])
            for key in [
                "processor_correct",
                "chat_template_correct",
                "vocab_compatible",
                "forward",
                "backward",
                "optimizer_step",
                "adapter_saved",
                "adapter_reload_generation_equal",
                "student_generation_deterministic",
                "teacher_scoring",
                "token_state_alignment",
                "all_finite",
            ]
        }
        checks.update(
            {
                "single_cuda_device": torch.cuda.device_count() == 1,
                "physical_vram_respected": int(backend["peak_reserved_bytes"])
                < torch.cuda.get_device_properties(0).total_memory,
                "full_distribution_semantics": backend["distillation_divergence"]
                == "JSD_beta_0.5",
                "normalized_update": local["status"] == "PASS",
                "strict_eight_same_task_hlocal_fixture": local["same_task_neighbors"] == 8
                and not local["cross_task_fallback"],
                "trl_qwen3_vl_officially_listed": False,
                "trl_support_claim_is_bounded": True,
            }
        )
        # Qwen3-VL is not in the current official tested-VLM list. This negative fact is
        # recorded, not treated as an engineering failure because independent qualification
        # is the predeclared requirement.
        pass_checks = {k: v for k, v in checks.items() if k != "trl_qwen3_vl_officially_listed"}
        passed = all(pass_checks.values())
        summary = {
            **identity(),
            "evidence_class": "MEASURED",
            "timestamp_start": read_json(directory / "START.json")["timestamp"],
            "timestamp_end": now(),
            "elapsed_seconds": time.perf_counter() - started,
            "status": "PASS" if passed else "FAILED",
            "checks": checks,
            "backend": backend,
            "normalization_hlocal": local,
            "versions": versions,
            "model_manifests": manifests,
            "model_license": "Apache-2.0",
            "code_licenses": {
                "transformers": "Apache-2.0",
                "trl": "Apache-2.0",
                "peft": "Apache-2.0",
            },
            "trl_current_docs_url": "https://huggingface.co/docs/trl/main/en/distillation_trainer",
            "trl_tested_vlms": ["Gemma 3", "LLaVA-NeXT", "Qwen2-VL", "Qwen2.5-VL"],
            "trl_qwen3_vl_explicitly_listed": False,
            "trl_claim": "engineering_reference_only_independently_qualified",
            "telemetry": telemetry,
            "scientific_outcome_measurement": False,
            "protected_data_accessed": False,
            "cpu_fallback": False,
            **storage(),
        }
        output = ART / "qualification/BACKEND_LICENSE_REQUALIFIED.json"
        write_once(output, summary)
        write_once(
            directory / "END.json",
            {
                **identity(),
                "timestamp": now(),
                "status": summary["status"],
                "exit_status": 0 if passed else 1,
                "elapsed_seconds": summary["elapsed_seconds"],
                "telemetry": telemetry,
                "summary_sha256": sha256_file(output),
            },
        )
        if not passed:
            raise RuntimeError(f"Backend qualification failed: {pass_checks}")
        checkpoint(
            "V34-CP01_BACKEND_LICENSE_REQUALIFIED",
            "PASS",
            "Pinned Apache-2.0 Qwen3-VL student/teacher independently passed multimodal "
            "generation, aligned full-distribution JSD, LoRA update/reload, normalized "
            "adapter update, and strict eight-neighbor H_local engineering checks. Current "
            "TRL docs do not explicitly list Qwen3-VL; no official-support claim is made.",
            [
                output,
                ROOT / "configs/v3.4/backend.yaml",
                ROOT / "data/manifests/v3.4/MODEL_BACKEND_LICENSE_LEDGER.yaml",
                Path(telemetry),
            ],
        )
        print(json.dumps({"status": "PASS", "output": str(output), "checks": checks}, indent=2))
    except BaseException as error:
        failure = directory / "FAILURE.json"
        if not failure.exists():
            write_once(
                failure,
                {
                    **identity(),
                    "timestamp": now(),
                    "status": "FAILED",
                    "exception": type(error).__name__,
                    "message": str(error),
                    "telemetry": telemetry,
                },
            )
        raise


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


if __name__ == "__main__":
    main()
