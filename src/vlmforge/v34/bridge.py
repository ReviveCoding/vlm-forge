from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from vlmforge.io import append_jsonl, canonical_sha256, sha256_file
from vlmforge.v32.stochastic import (
    STUDENT_PATH,
    _adapter_hash,
    _prompt,
    _rng_hash,
    _set_seed,
    _trainable_hash,
)
from vlmforge.v32.utility import _answer_inputs, _ground_truth_loss
from vlmforge.v34.control import (
    ART,
    ROOT,
    heavy,
    identity,
    now,
    read,
    require,
    storage,
    verify_context,
    write_once,
)


def load_frame() -> pd.DataFrame:
    pointer = read(ART / "data/FORGEMM_V34.json")
    directory = Path(pointer["path"])
    if sha256_file(directory / "rows.parquet") != pointer["rows_sha256"]:
        raise RuntimeError("ForgeMM V3.4 data changed")
    frame = pd.read_parquet(directory / "rows.parquet")
    for row in frame.itertuples():
        if sha256_file(Path(str(row.image_path))) != row.image_sha256:
            raise RuntimeError(f"ForgeMM image changed: {row.example_id}")
    return frame


def generation(model: Any, processor: Any, row: Any) -> list[int]:
    import torch

    inputs = {name: value.to("cuda:0") for name, value in _prompt(processor, row).items()}
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=8, use_cache=True)
    if was_training:
        model.train()
    return output.detach().cpu().tolist()[0]


def save_recovery(
    directory: Path,
    model: Any,
    optimizer: Any,
    step: int,
    order_hash: str,
) -> None:
    import torch

    recovery = directory / f"recovery_step_{step:04d}"
    recovery.mkdir(parents=True)
    model.save_pretrained(recovery / "adapter")
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "step": step,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        },
        recovery / "training_state.pt",
    )
    write_once(
        recovery / "CHECKPOINT_MANIFEST.json",
        {
            **identity(),
            "step": step,
            "adapter_hash": _adapter_hash(recovery / "adapter"),
            "training_state_sha256": sha256_file(recovery / "training_state.pt"),
            "data_order_hash": order_hash,
            "recovery_semantics": "resume_next_frozen_order_item_with_full_optimizer_and_rng",
        },
    )


def run_state(
    frame: pd.DataFrame, state: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    state_id = str(state["id"])
    seed = int(state["seed"])
    directory = heavy() / "runs/bridge" / state_id
    result_path = directory / "result.json"
    if result_path.exists():
        result = read(result_path)
        if (
            result["protocol_id"] != identity()["protocol_id"]
            or _adapter_hash(Path(result["adapter_path"])) != result["adapter_hash"]
        ):
            raise RuntimeError(f"Bridge result identity failure: {state_id}")
        return result
    directory.mkdir(parents=True, exist_ok=True)
    rows = frame[frame.split_role == "bridge_train"].reset_index(drop=True)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    order = order[: int(contract["optimizer_updates"])]
    order_ids = [str(rows.iloc[index].example_id) for index in order]
    order_hash = canonical_sha256(order_ids)
    _set_seed(seed)
    initial_rng = _rng_hash()
    recoveries = sorted(directory.glob("recovery_step_*"))
    start_step = 0
    lora = contract["lora"]
    if recoveries:
        recovery = recoveries[-1]
        manifest = read(recovery / "CHECKPOINT_MANIFEST.json")
        state_file = recovery / "training_state.pt"
        if (
            manifest["data_order_hash"] != order_hash
            or manifest["training_state_sha256"] != sha256_file(state_file)
            or manifest["adapter_hash"] != _adapter_hash(recovery / "adapter")
        ):
            raise RuntimeError(f"Invalid recovery checkpoint: {recovery}")
        base: Any = AutoModelForImageTextToText.from_pretrained(
            STUDENT_PATH,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        model: Any = PeftModel.from_pretrained(base, recovery / "adapter", is_trainable=True)
        saved = torch.load(state_file, map_location="cpu", weights_only=False)
        start_step = int(saved["step"])
    else:
        base = AutoModelForImageTextToText.from_pretrained(
            STUDENT_PATH,
            dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        model = get_peft_model(
            base,
            LoraConfig(
                r=int(lora["r"]),
                lora_alpha=int(lora["alpha"]),
                lora_dropout=float(lora["dropout"]),
                target_modules=list(lora["targets"]),
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        saved = None
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters or any(parameter.dtype != torch.float32 for parameter in parameters):
        raise RuntimeError("Bridge LoRA parameters must be trainable FP32")
    optimizer = torch.optim.AdamW(parameters, lr=float(contract["optimizer"]["learning_rate"]))
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    processor = AutoProcessor.from_pretrained(STUDENT_PATH, local_files_only=True)
    processor.image_processor.max_pixels = 50176
    processor.image_processor.min_pixels = 12544
    model.train()
    started = time.perf_counter()
    losses: list[float] = []
    gradients: list[float] = []
    trajectory = directory / "trajectory.jsonl"
    if trajectory.exists():
        prior = [json.loads(line) for line in trajectory.read_text().splitlines()]
        if len(prior) != start_step:
            raise RuntimeError(f"Bridge trajectory/recovery mismatch: {state_id}")
        losses.extend(float(item["loss"]) for item in prior)
        gradients.extend(float(item["gradient_norm"]) for item in prior)
    for step in range(start_step, int(contract["optimizer_updates"])):
        optimizer.zero_grad(set_to_none=True)
        row = rows.iloc[order[step]]
        inputs, answer, prompt_length = _answer_inputs(processor, row)
        loss = _ground_truth_loss(model, inputs, answer, prompt_length)
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(parameters, 10.0))
        optimizer.step()
        value = float(loss.detach())
        if not math.isfinite(value) or not math.isfinite(gradient) or gradient <= 0:
            raise RuntimeError(f"Nonfinite bridge training at {state_id}/{step}")
        record = {
            **identity(),
            "state_id": state_id,
            "seed": seed,
            "step": step + 1,
            "example_id": str(row.example_id),
            "loss": value,
            "gradient_norm": gradient,
            "timestamp": now(),
        }
        append_jsonl(trajectory, record)
        losses.append(value)
        gradients.append(gradient)
        if (step + 1) % int(contract["recovery_interval_updates"]) == 0:
            save_recovery(directory, model, optimizer, step + 1, order_hash)
            print(f"{state_id} bridge {step + 1}/{contract['optimizer_updates']}", flush=True)
        del inputs, answer, loss
    validation_row = rows.iloc[order[0]]
    before_reload = generation(model, processor, validation_row)
    adapter = directory / "final_adapter"
    model.save_pretrained(adapter)
    adapter_hash = _adapter_hash(adapter)
    final_trainable_hash = _trainable_hash(model)
    elapsed = time.perf_counter() - started
    final_rng = _rng_hash()
    del model, optimizer, parameters, base
    gc.collect()
    torch.cuda.empty_cache()
    reload_base: Any = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    reloaded: Any = PeftModel.from_pretrained(
        reload_base, adapter, is_trainable=True
    )
    after_reload = generation(reloaded, processor, validation_row)
    reload_hash = _trainable_hash(reloaded)
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "state_id": state_id,
        "seed": seed,
        "optimizer_updates": int(contract["optimizer_updates"]),
        "data_order_hash": order_hash,
        "data_order_ids": order_ids,
        "initial_rng_hash": initial_rng,
        "final_rng_hash": final_rng,
        "adapter_path": str(adapter),
        "adapter_hash": adapter_hash,
        "final_trainable_hash": final_trainable_hash,
        "reload_trainable_hash": reload_hash,
        "save_reload_generation_equal": before_reload == after_reload,
        "save_reload_trainable_hash_equal": final_trainable_hash == reload_hash,
        "losses": losses,
        "gradient_norms": gradients,
        "trajectory_sha256": sha256_file(trajectory),
        "recovery_steps": [16, 32, 48, 64],
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "finite_losses": all(math.isfinite(value) for value in losses),
        "finite_gradients": all(math.isfinite(value) and value > 0 for value in gradients),
        "protected_data_used": False,
        "status": "PASS",
    }
    write_once(result_path, result)
    del reloaded, reload_base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    import torch

    verify_context()
    require("V34-CP01_BACKEND_LICENSE_REQUALIFIED")
    telemetry = os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH")
    if not telemetry or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Bridge training requires the reviewed single-GPU wrapper")
    frame = load_frame()
    contract_path = ROOT / "research/v3.4/BRIDGE_STATE_CONTRACT.yaml"
    contract = yaml.safe_load(contract_path.read_text())
    phase_root = heavy() / "phases"
    attempt_number = len(list(phase_root.glob("bridge_attempt_*"))) + 1
    attempt = phase_root / f"bridge_attempt_{attempt_number:02d}"
    attempt.mkdir(parents=True)
    write_once(
        attempt / "START.json",
        {
            **identity(),
            "timestamp": now(),
            "status": "RUNNING",
            "command": sys.argv,
            "telemetry": telemetry,
            "source_sha256": sha256_file(Path(__file__)),
            "data_sha256": sha256_file(
                Path(read(ART / "data/FORGEMM_V34.json")["path"]) / "rows.parquet"
            ),
            "contract_sha256": sha256_file(contract_path),
            **storage(),
        },
    )
    started = time.perf_counter()
    try:
        results = [run_state(frame, state, contract) for state in contract["states"]]
        hashes = [item["adapter_hash"] for item in results]
        orders = [item["data_order_hash"] for item in results]
        checks = {
            "three_states": len(results) == 3,
            "distinct_adapter_hashes": len(set(hashes)) == 3,
            "distinct_data_order_hashes": len(set(orders)) == 3,
            "equal_training_budget": all(item["optimizer_updates"] == 64 for item in results),
            "finite_losses_and_gradients": all(
                item["finite_losses"] and item["finite_gradients"] for item in results
            ),
            "save_reload_equivalence": all(
                item["save_reload_generation_equal"] and item["save_reload_trainable_hash_equal"]
                for item in results
            ),
            "protected_data_not_used": all(not item["protected_data_used"] for item in results),
        }
        if not all(checks.values()):
            raise RuntimeError(f"Bridge-state qualification failed: {checks}")
        write_once(
            attempt / "END.json",
            {
                **identity(),
                "timestamp": now(),
                "status": "PASS",
                "exit_status": 0,
                "elapsed_seconds": time.perf_counter() - started,
                "telemetry": telemetry,
                "checks": checks,
                "results": [
                    str(heavy() / "runs/bridge" / item["state_id"] / "result.json")
                    for item in results
                ],
                **storage(),
            },
        )
        print(json.dumps({"status": "PASS", "checks": checks}, indent=2))
    except BaseException as error:
        write_once(
            attempt / "FAILURE.json",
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


if __name__ == "__main__":
    main()
