from __future__ import annotations

import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from vlmforge.evaluation import (
    _adapter,
    _generate,
    _image,
    _prompt,
)
from vlmforge.io import atomic_write_json, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.training import _locked_model_paths, _processor, _require_cuda, _set_seed


def _telemetry(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise RuntimeError("Periodic GPU telemetry was not created by the wrapper")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        raise RuntimeError("Periodic GPU telemetry has no samples")
    numeric = {
        key: [float(row[key]) for row in rows]
        for key in [
            "utilization_gpu_percent",
            "memory_used_mib",
            "temperature_c",
            "power_w",
        ]
    }
    return {
        "samples": len(rows),
        "path": str(path),
        "sha256": sha256_file(path),
        **{f"{key}_mean": float(np.mean(values)) for key, values in numeric.items()},
        **{f"{key}_max": float(np.max(values)) for key, values in numeric.items()},
    }


def benchmark(config_path: Path) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    _require_cuda()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    _set_seed(int(config["seed"]))
    selection = json.loads(
        (repo_root() / "artifacts/evaluation/PROTECTED_SELECTION.json").read_text(encoding="utf-8")
    )
    frame = pd.read_parquet(selection["path"])
    frame = frame[frame.dataset == "ForgeMM_structural_holdout"].sort_values("example_id")
    count = int(config["warmup_steps"]) + int(config["measurement_steps"])
    frame = frame.head(count)
    protected = yaml.safe_load(
        (repo_root() / "configs/eval/protected.yaml").read_text(encoding="utf-8")
    )
    generation = protected["generation"]
    student_path, _ = _locked_model_paths()
    processor = _processor(student_path, generation["image_max_pixels"])
    results: dict[str, Any] = {}
    for method in config["methods"]:
        _, adapter_path = _adapter(str(method), int(config["training_seed"]))
        base = AutoModelForImageTextToText.from_pretrained(
            student_path,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        model = PeftModel.from_pretrained(base, adapter_path)
        model.eval()
        latencies: list[float] = []
        output_tokens = 0
        torch.cuda.reset_peak_memory_stats(0)
        started = time.perf_counter()
        for index, row in enumerate(frame.itertuples()):
            prompt = _prompt(str(row.question), [], generation["answer_instruction"])
            generated = _generate(
                model, processor, prompt, _image(row), int(generation["max_new_tokens"])
            )
            if index >= int(config["warmup_steps"]):
                latencies.append(float(generated["latency"]))
                output_tokens += len(generated["output_token_ids"])
        measured_seconds = sum(latencies)
        training = json.loads(
            (heavy_root() / "runs" / f"CONF-{method}-S4-1729/result.json").read_text(
                encoding="utf-8"
            )
        )
        results[str(method)] = {
            "measurement_examples": len(latencies),
            "samples_per_second": len(latencies) / measured_seconds,
            "rollout_tokens_per_second": output_tokens / measured_seconds,
            "effective_output_tokens_per_second": output_tokens / measured_seconds,
            "teacher_tokens_per_training_second": training["teacher_tokens"]
            / training["elapsed_seconds"],
            "step_latency_seconds_mean": float(np.mean(latencies)),
            "step_latency_seconds_p95": float(np.quantile(latencies, 0.95)),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
            "elapsed_seconds_including_warmup": time.perf_counter() - started,
        }
        del model, base
        gc.collect()
        torch.cuda.empty_cache()
    telemetry_path = Path(os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH", ""))
    payload = {
        "evidence_class": "MEASURED",
        "experiment_id": config["experiment_id"],
        "device": "cuda:0",
        "compile_enabled": config["compile_enabled"],
        "vllm_enabled": config["vllm_enabled"],
        "methods": results,
        "telemetry": _telemetry(telemetry_path),
        "config_sha256": sha256_file(config_path),
        "limitations": [
            "Effective token throughput covers generated output tokens only.",
            "Teacher token throughput is derived from confirmatory training elapsed time.",
            "The benchmark is eight measured examples after two warmups per method.",
        ],
    }
    output = repo_root() / "artifacts/analysis/systems_benchmark.json"
    atomic_write_json(output, payload)
    return payload


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
