from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, cast

import yaml

from vlmforge.io import atomic_write_json, sha256_file
from vlmforge.paths import heavy_root
from vlmforge.training import (
    _backend,
    _evaluate_model,
    _locked_model_paths,
    _manifest_files,
    _processor,
    _require_cuda,
    _set_seed,
    _write_recovery_manifest,
)


def _config(path: Path) -> dict[str, Any]:
    result = cast(dict[str, Any], yaml.safe_load(path.read_text(encoding="utf-8")))
    result["__config_path__"] = str(path.resolve())
    return result


def run(config_path: Path) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    _require_cuda()
    config = _config(config_path)
    _set_seed(config["seed"])
    source_result_path = heavy_root() / "runs" / config["source_opd_run_id"] / "result.json"
    retention_result_path = heavy_root() / "runs" / config["retention_run_id"] / "result.json"
    source_result = json.loads(source_result_path.read_text(encoding="utf-8"))
    retention_result = json.loads(retention_result_path.read_text(encoding="utf-8"))
    if retention_result["selected_retention"] != config["required_retention"]:
        raise RuntimeError("M7 config does not match the development-selected retention method")
    selected_adapter = Path(retention_result["selected_adapter"])
    run_dir = heavy_root() / "runs" / config["experiment_id"]
    final_adapter = run_dir / "final_adapter"
    if run_dir.exists():
        raise FileExistsError(f"M7 run is immutable: {run_dir}")
    run_dir.mkdir(parents=True)
    shutil.copytree(selected_adapter, final_adapter)
    student_path, _ = _locked_model_paths()
    processor = _processor(student_path, config["image_max_pixels"])
    torch.cuda.reset_peak_memory_stats(0)
    started = time.perf_counter()
    base = AutoModelForImageTextToText.from_pretrained(
        student_path,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, final_adapter)
    diagnostic = _evaluate_model(
        model,
        processor,
        run_dir,
        config["method"],
        config["seed"],
        max_examples=config["max_examples"],
        max_new_tokens=config["max_new_tokens"],
        answer_instruction=config.get("diagnostic_answer_instruction", ""),
    )
    elapsed = time.perf_counter() - started
    result = {
        "evidence_class": "DERIVED",
        "experiment_id": config["experiment_id"],
        "method": config["method"],
        "composition": (
            f"measured_M6_followed_by_measured_selected_{retention_result['selected_retention']}"
        ),
        "source_opd_result_sha256": sha256_file(source_result_path),
        "retention_result_sha256": sha256_file(retention_result_path),
        "gate": source_result["selection"],
        "retention": retention_result["selected_retention"],
        "adapter_hashes": _manifest_files(final_adapter),
        "diagnostic_evaluation": diagnostic,
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "student_model": _backend()["student_model"],
        "config_sha256": sha256_file(config_path),
        "protected_data_used": False,
    }
    atomic_write_json(run_dir / "result.json", result)
    total_steps = int(source_result["global_step"]) + 2
    config["max_steps"] = total_steps
    _write_recovery_manifest(
        run_dir,
        config,
        "COMPLETE",
        total_steps,
        None,
        source_result["gpu_hours"] + retention_result["gpu_hours"] + elapsed / 3600,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.config), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
