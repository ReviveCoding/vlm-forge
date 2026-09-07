from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import joblib  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer  # type: ignore[import-untyped]
from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]
from sklearn.metrics import mean_absolute_error, mean_squared_error  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import OneHotEncoder  # type: ignore[import-untyped]

from vlmforge.io import append_jsonl, atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root
from vlmforge.v32.checkpoints import create, validate
from vlmforge.v32.identity import evidence_root, identity, repository_root
from vlmforge.v32.stochastic import (
    STUDENT_PATH,
    _adapter_hash,
    _jsd,
    _load_teacher,
    _processor,
    _prompt,
    _rollout,
    _set_seed,
    _trainable_hash,
)


def _development_frame() -> pd.DataFrame:
    pointer = json.loads(
        (repository_root() / "data/FORGEMM_DEVELOPMENT_BUILD.json").read_text(encoding="utf-8")
    )
    path = Path(pointer["path"]) / "rows.parquet"
    if sha256_file(path) != pointer["rows_sha256"]:
        raise RuntimeError("ForgeMM V3.2 rows hash mismatch")
    return pd.read_parquet(path)


def _stratified(frame: pd.DataFrame, role: str, count: int) -> pd.DataFrame:
    selected = frame[frame.split_role == role].sort_values(
        ["task_family", "difficulty", "example_id"]
    )
    groups = list(selected.groupby(["task_family", "difficulty"], sort=True))
    base, remainder = divmod(count, len(groups))
    pieces = [group.head(base + int(index < remainder)) for index, (_, group) in enumerate(groups)]
    result = pd.concat(pieces, ignore_index=True).sort_values("example_id").reset_index(drop=True)
    if len(result) != count or result.example_id.nunique() != count:
        raise RuntimeError(f"Unable to select {count} stratified rows for {role}")
    return result


def _answer_inputs(processor: Any, row: Any) -> tuple[dict[str, Any], Any, int]:
    import torch

    prompt = _prompt(processor, row)
    prompt_length = int(prompt["input_ids"].shape[1])
    answer_ids = processor.tokenizer(str(row.answer), add_special_tokens=False)["input_ids"]
    if not answer_ids:
        raise RuntimeError(f"Empty answer tokenization: {row.example_id}")
    answer = torch.tensor([answer_ids], dtype=prompt["input_ids"].dtype).to("cuda:0")
    full = {key: value.to("cuda:0") for key, value in prompt.items()}
    full["input_ids"] = torch.cat([full["input_ids"], answer], dim=1)
    full["attention_mask"] = torch.cat([full["attention_mask"], torch.ones_like(answer)], dim=1)
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in full:
            full[key] = torch.cat([full[key], full[key].new_zeros(answer.shape)], dim=1)
    return full, answer, prompt_length


def _ground_truth_loss(model: Any, inputs: dict[str, Any], answer: Any, prompt_length: int) -> Any:
    import torch.nn.functional as functional

    output = model(**inputs, use_cache=False)
    logits = output.logits[:, prompt_length - 1 : -1, :].float()
    if logits.shape[1] != answer.shape[1]:
        raise RuntimeError("Ground-truth token-state alignment failed")
    return functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), answer.reshape(-1))


def _train_m1(config_path: Path, frame: pd.DataFrame) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    _set_seed(seed)
    run_directory = heavy_root() / "v3.2/runs" / str(config["experiment_id"])
    result_path = run_directory / "result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["protocol_id"] != identity()["protocol_id"]:
            raise RuntimeError("Existing V32 M1 protocol mismatch")
        return cast(dict[str, Any], result)
    run_directory.mkdir(parents=True, exist_ok=True)
    processor = _processor(int(config["image_max_pixels"]))
    base = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    student = get_peft_model(
        base,
        LoraConfig(
            r=int(config["lora"]["r"]),
            lora_alpha=int(config["lora"]["alpha"]),
            lora_dropout=float(config["lora"]["dropout"]),
            target_modules=list(config["lora"]["targets"]),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(config["learning_rate"]))
    rows = _stratified(frame, str(config["dataset_role"]), int(config["candidate_rows"]))
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    losses: list[float] = []
    gradients: list[float] = []
    student.train()
    student.config.use_cache = False  # type: ignore[union-attr]
    started = time.perf_counter()
    for step in range(int(config["optimizer_steps"])):
        row = rows.iloc[order[step]]
        inputs, answer, prompt_length = _answer_inputs(processor, row)
        optimizer.zero_grad(set_to_none=True)
        loss = _ground_truth_loss(student, inputs, answer, prompt_length)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(trainable, 10.0)
        optimizer.step()
        loss_value, grad_value = float(loss.detach()), float(grad.detach())
        if not math.isfinite(loss_value) or not math.isfinite(grad_value) or grad_value <= 0:
            raise RuntimeError(f"Invalid M1 update: {loss_value}, {grad_value}")
        losses.append(loss_value)
        gradients.append(grad_value)
        del inputs, answer, loss
    adapter = run_directory / "final_adapter"
    student.save_pretrained(str(adapter))
    elapsed = time.perf_counter() - started
    result = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "protocol_id": identity()["protocol_id"],
        "experiment_id": config["experiment_id"],
        "method": "M1_bridge_SFT",
        "seed": seed,
        "optimizer_steps": int(config["optimizer_steps"]),
        "data_order_hash": canonical_sha256([str(rows.iloc[index].example_id) for index in order]),
        "loss_trajectory": losses,
        "gradient_norm_trajectory": gradients,
        "adapter_path": str(adapter),
        "adapter_hash": _adapter_hash(adapter),
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "protected_data_used": False,
    }
    atomic_write_json(result_path, result)
    del optimizer, student, base
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _distribution_features(student_logits: Any, teacher_logits: Any) -> dict[str, float]:
    import torch

    student_logp = torch.log_softmax(student_logits.float(), dim=-1)
    teacher_logp = torch.log_softmax(teacher_logits.float(), dim=-1)
    student_p, teacher_p = student_logp.exp(), teacher_logp.exp()
    student_top = torch.topk(student_p, 2, dim=-1).values
    teacher_top = torch.topk(teacher_p, 2, dim=-1).values
    return {
        "student_entropy": float((-(student_p * student_logp).sum(dim=-1).mean()).detach()),
        "student_margin": float((student_top[..., 0] - student_top[..., 1]).mean().detach()),
        "teacher_entropy": float((-(teacher_p * teacher_logp).sum(dim=-1).mean()).detach()),
        "teacher_margin": float((teacher_top[..., 0] - teacher_top[..., 1]).mean().detach()),
        "student_teacher_jsd": float(_jsd(student_logits, teacher_logits, 0.5).detach()),
        "first_token_agreement": float(
            (student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1)).float().mean()
        ),
    }


def _gradients(trainable: list[Any]) -> list[Any]:
    return [
        parameter.grad.detach().float().clone()
        if parameter.grad is not None
        else parameter.detach().float().new_zeros(parameter.shape)
        for parameter in trainable
    ]


def _gradient_metrics(left: list[Any], right: list[Any]) -> tuple[float, float, float, float]:
    import torch

    dot = torch.stack([torch.sum(a * b) for a, b in zip(left, right, strict=True)]).sum()
    left_norm = torch.sqrt(torch.stack([torch.sum(value * value) for value in left]).sum())
    right_norm = torch.sqrt(torch.stack([torch.sum(value * value) for value in right]).sum())
    cosine = dot / (left_norm * right_norm + 1e-12)
    projection = dot / (right_norm + 1e-12)
    return float(cosine), float(left_norm), float(right_norm), float(projection)


def _mine(
    utility_config: dict[str, Any],
    gate_contract: dict[str, Any],
    frame: pd.DataFrame,
    m1: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    processor = _processor(int(utility_config["image_max_pixels"]))
    base = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH,
        dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    student = PeftModel.from_pretrained(base, Path(m1["adapter_path"]), is_trainable=True)
    student.eval()
    student.config.use_cache = False
    teacher = _load_teacher()
    trainable = [parameter for parameter in student.parameters() if parameter.requires_grad]
    counts = utility_config["utility_subset"]
    selections = [
        ("gate_train", _stratified(frame, "gate_train", int(counts["gate_train"])), False),
        (
            "gate_calibration_dev",
            _stratified(frame, "gate_calibration_dev", int(counts["gate_calibration_dev"])),
            False,
        ),
        (
            "one_step_validation",
            _stratified(frame, "utility_mining", int(counts["utility_mining"])),
            True,
        ),
    ]
    raw_path = evidence_root() / "utility/gradient_utility.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raise RuntimeError(f"Immutable utility evidence exists: {raw_path}")
    records: list[dict[str, Any]] = []
    initial_hash = _trainable_hash(student)
    started = time.perf_counter()
    for subset, rows, validate_step in selections:
        for row in rows.itertuples():
            prompt = _prompt(processor, row)
            completion, kd_inputs = _rollout(
                student, prompt, int(utility_config["max_completion_tokens"])
            )
            prompt_length = int(prompt["input_ids"].shape[1])
            student.zero_grad(set_to_none=True)
            student_output = student(**kd_inputs, use_cache=False)
            with torch.inference_mode():
                teacher_output = teacher(**kd_inputs, use_cache=False)
            student_logits = student_output.logits[:, prompt_length - 1 : -1, :]
            teacher_logits = teacher_output.logits[:, prompt_length - 1 : -1, :]
            if (
                student_logits.shape != teacher_logits.shape
                or student_logits.shape[1] != completion.shape[1]
            ):
                raise RuntimeError("Utility KD token alignment failed")
            features = _distribution_features(student_logits, teacher_logits)
            kd_loss = _jsd(
                student_logits, teacher_logits, float(utility_config["distillation"]["beta"])
            )
            kd_loss.backward()
            kd_gradients = _gradients(trainable)
            student.zero_grad(set_to_none=True)
            gt_inputs, answer, gt_prompt_length = _answer_inputs(processor, row)
            gt_loss = _ground_truth_loss(student, gt_inputs, answer, gt_prompt_length)
            gt_loss.backward()
            gt_gradients = _gradients(trainable)
            utility, kd_norm, gt_norm, projection = _gradient_metrics(kd_gradients, gt_gradients)
            observed_change: float | None = None
            if validate_step:
                snapshots = [parameter.detach().clone() for parameter in trainable]
                scale = float(utility_config["one_step_parameter_l2_norm"]) / (kd_norm + 1e-12)
                with torch.no_grad():
                    for parameter, gradient in zip(trainable, kd_gradients, strict=True):
                        parameter.add_(gradient.to(parameter.dtype), alpha=-scale)
                with torch.inference_mode():
                    post_loss = _ground_truth_loss(student, gt_inputs, answer, gt_prompt_length)
                observed_change = float(gt_loss.detach() - post_loss.detach())
                with torch.no_grad():
                    for parameter, snapshot in zip(trainable, snapshots, strict=True):
                        parameter.copy_(snapshot)
            record = {
                "protocol_id": identity()["protocol_id"],
                "experiment_id": "V32-GRADIENT-UTILITY-256",
                "evidence_class": "MEASURED",
                "subset": subset,
                "example_id": row.example_id,
                "task_family": row.task_family,
                "difficulty": row.difficulty,
                "student_checkpoint_hash": initial_hash,
                "teacher_identity": "Qwen/Qwen3-VL-4B-Instruct",
                "completion_token_ids": completion.detach().cpu().tolist()[0],
                "completion_length": int(completion.shape[1]),
                "question_token_length": len(
                    processor.tokenizer(str(row.question), add_special_tokens=False)["input_ids"]
                ),
                **features,
                "kd_loss": float(kd_loss.detach()),
                "ground_truth_loss": float(gt_loss.detach()),
                "kd_gradient_norm": kd_norm,
                "ground_truth_gradient_norm": gt_norm,
                "u_grad": utility,
                "u_proj": projection,
                "observed_one_step_loss_improvement": observed_change,
                "ground_truth_used_as_gate_feature": False,
            }
            append_jsonl(raw_path, record)
            records.append(record)
            student.zero_grad(set_to_none=True)
            del prompt, completion, kd_inputs, student_output, teacher_output
            del student_logits, teacher_logits, kd_loss, gt_inputs, answer, gt_loss
            if len(records) % 16 == 0:
                print(f"UTILITY_PROGRESS {len(records)}/256", flush=True)
    if _trainable_hash(student) != initial_hash:
        raise RuntimeError("Utility mining changed the frozen student adapter state")
    elapsed = time.perf_counter() - started
    evidence = {
        "path": str(raw_path),
        "sha256": sha256_file(raw_path),
        "elapsed_seconds": elapsed,
        "gpu_hours": elapsed / 3600,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
    }
    del student, base, teacher
    gc.collect()
    torch.cuda.empty_cache()
    return records, evidence


def _spearman(left: list[float], right: list[float]) -> float:
    return float(pd.Series(left).rank().corr(pd.Series(right).rank()))


def _gate(records: list[dict[str, Any]], contract: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    frame = pd.DataFrame(records)
    train = frame[frame.subset == "gate_train"].copy()
    evaluation = frame[frame.subset == "gate_calibration_dev"].copy()
    numeric = [
        "student_entropy",
        "student_margin",
        "teacher_entropy",
        "teacher_margin",
        "student_teacher_jsd",
        "first_token_agreement",
        "completion_length",
        "question_token_length",
    ]
    categorical = ["task_family", "difficulty"]
    features = numeric + categorical
    model_config = contract["model"]
    model = Pipeline(
        [
            (
                "features",
                ColumnTransformer(
                    [("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)],
                    remainder="passthrough",
                ),
            ),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=int(model_config["n_estimators"]),
                    max_depth=int(model_config["max_depth"]),
                    min_samples_leaf=int(model_config["min_samples_leaf"]),
                    random_state=int(model_config["random_state"]),
                    n_jobs=1,
                ),
            ),
        ]
    )
    model.fit(train[features], train.u_grad)
    predicted = model.predict(evaluation[features])
    actual = evaluation.u_grad.to_numpy(dtype=float)
    threshold = float(
        contract["decision_policy"]["apply_kd_update_when_predicted_utility_at_least"]
    )
    materially_positive = actual >= 0.10
    harmful = actual <= -0.10
    accepted = predicted >= threshold
    top_count = max(1, math.ceil(len(predicted) * 0.25))
    top_indices = np.argsort(predicted)[-top_count:]
    bins = pd.DataFrame({"predicted": predicted, "actual": actual})
    bins["bin"] = pd.qcut(bins.predicted.rank(method="first"), q=4, labels=False)
    calibration = [
        {
            "bin": int(str(bin_id)),
            "count": len(group),
            "mean_predicted": float(group.predicted.mean()),
            "mean_actual": float(group.actual.mean()),
        }
        for bin_id, group in bins.groupby("bin")
    ]
    metrics = {
        "spearman": _spearman(predicted.tolist(), actual.tolist()),
        "pearson": float(np.corrcoef(predicted, actual)[0, 1]),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "sign_accuracy": float(np.mean((predicted >= 0) == (actual >= 0))),
        "top_quartile_materially_positive_precision": float(
            np.mean(materially_positive[top_indices])
        ),
        "harmful_update_rejection": float(np.mean(~accepted[harmful])) if harmful.any() else 0.0,
        "harmful_false_accept_rate": float(np.mean(accepted[harmful])) if harmful.any() else 1.0,
        "materially_harmful_evaluation_examples": int(harmful.sum()),
        "materially_positive_evaluation_examples": int(materially_positive.sum()),
        "utility_bin_calibration": calibration,
    }
    evaluation = evaluation.assign(gate_score=predicted, gate_accept=accepted)
    predictions_path = repository_root() / "gate/gate_calibration_predictions.csv"
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation[
        ["example_id", "task_family", "difficulty", "u_grad", "gate_score", "gate_accept"]
    ].to_csv(predictions_path, index=False)
    model_path = evidence_root() / "gate/G_U3_random_forest.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return {
        "gate_id": contract["gate_id"],
        "information_class": contract["information_class"],
        "features": features,
        "prohibited_features_used": [],
        "train_examples": len(train),
        "evaluation_examples": len(evaluation),
        "metrics": metrics,
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "predictions_path": str(predictions_path),
        "predictions_sha256": sha256_file(predictions_path),
    }, predictions_path


def run(
    m1_config_path: Path,
    utility_config_path: Path,
    gate_contract_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    import torch

    cp03_paths = sorted(
        (repository_root() / "checkpoints").glob("V32-CP03_STOCHASTIC_TRAINING_VALID_attempt_*")
    )
    if not cp03_paths or validate(cp03_paths[-1]):
        raise RuntimeError("V32-CP04 requires valid V32-CP03")
    cp03 = json.loads((cp03_paths[-1] / "checkpoint.json").read_text(encoding="utf-8"))
    if cp03["decision"] != "PASS" or cp03["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("V32-CP03 decision or identity mismatch")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU is required; CPU fallback is prohibited")
    torch.cuda.set_device(0)
    torch.empty(1, device="cuda:0")
    torch.cuda.reset_peak_memory_stats(0)
    utility_config = yaml.safe_load(utility_config_path.read_text(encoding="utf-8"))
    gate_contract = yaml.safe_load(gate_contract_path.read_text(encoding="utf-8"))
    frame = _development_frame()
    started_at = datetime.now(timezone.utc)
    m1 = _train_m1(m1_config_path, frame)
    records, raw_evidence = _mine(utility_config, gate_contract, frame, m1)
    gate, predictions_path = _gate(records, gate_contract)
    utility_values = [float(record["u_grad"]) for record in records]
    one_step = [record for record in records if record["subset"] == "one_step_validation"]
    predicted_utility = [float(record["u_grad"]) for record in one_step]
    observed_utility = [float(record["observed_one_step_loss_improvement"]) for record in one_step]
    positive_prediction = np.asarray(predicted_utility) >= 0
    harmful_observed = np.asarray(observed_utility) < 0
    false_positive_rate = (
        float(np.mean(harmful_observed[positive_prediction])) if positive_prediction.any() else 1.0
    )
    one_step_metrics = {
        "examples": len(one_step),
        "spearman": _spearman(predicted_utility, observed_utility),
        "sign_agreement": float(
            np.mean((np.asarray(predicted_utility) >= 0) == (np.asarray(observed_utility) >= 0))
        ),
        "false_positive_harmful_update_rate": false_positive_rate,
        "observed_improvement_min": min(observed_utility),
        "observed_improvement_max": max(observed_utility),
    }
    informative = {
        "absolute_utility_at_least_0_10": sum(abs(value) >= 0.10 for value in utility_values),
        "utility_at_least_0_10": sum(value >= 0.10 for value in utility_values),
        "utility_at_most_minus_0_10": sum(value <= -0.10 for value in utility_values),
    }
    utility_contract_path = repo_root() / "research/v3.2/UTILITY_TARGET.yaml"
    utility_contract = yaml.safe_load(utility_contract_path.read_text(encoding="utf-8"))
    gate_minimums = gate_contract["qualification_minimums"]
    one_step_minimums = utility_contract["one_step_validation"]["minimums"]
    gate_metrics = gate["metrics"]
    validity = {
        "exact_utility_subset_complete": len(records) == 256,
        "informative_absolute_utility": informative["absolute_utility_at_least_0_10"] >= 150,
        "materially_positive_utility": informative["utility_at_least_0_10"] >= 50,
        "materially_negative_utility": informative["utility_at_most_minus_0_10"] >= 50,
        "one_step_spearman": one_step_metrics["spearman"] >= float(one_step_minimums["spearman"]),
        "one_step_sign_agreement": one_step_metrics["sign_agreement"]
        >= float(one_step_minimums["sign_agreement"]),
        "one_step_false_positive_rate": one_step_metrics["false_positive_harmful_update_rate"]
        <= float(one_step_minimums["maximum_false_positive_harmful_update_rate"]),
        "gate_spearman": gate_metrics["spearman"] >= float(gate_minimums["gate_spearman"]),
        "gate_sign_accuracy": gate_metrics["sign_accuracy"]
        >= float(gate_minimums["gate_sign_accuracy"]),
        "gate_harmful_rejection": gate_metrics["harmful_update_rejection"]
        >= float(gate_minimums["harmful_update_rejection"]),
        "gate_top_quartile_precision": gate_metrics["top_quartile_materially_positive_precision"]
        >= float(gate_minimums["top_quartile_materially_positive_precision"]),
        "gate_harmful_false_accept_rate": gate_metrics["harmful_false_accept_rate"]
        <= float(gate_minimums["maximum_harmful_false_accept_rate"]),
        "no_ground_truth_gate_features": not gate["prohibited_features_used"],
        "m13_information_class_declared": gate["information_class"]
        == gate_contract["m13_information_class"],
        "protected_data_not_used": True,
    }
    passed = all(validity.values())
    result = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "status": "PASS" if passed else "ITERATE",
        "checkpoint_gate": "V32-CP04_UTILITY_GATE_VALID",
        "protocol_id": identity()["protocol_id"],
        "timestamp_start": started_at.isoformat(),
        "timestamp_end": datetime.now(timezone.utc).isoformat(),
        "m1_config_sha256": sha256_file(m1_config_path),
        "utility_config_sha256": sha256_file(utility_config_path),
        "gate_contract_sha256": sha256_file(gate_contract_path),
        "utility_contract_sha256": sha256_file(utility_contract_path),
        "m1": m1,
        "utility_target": "adapter-gradient-alignment-v1",
        "utility_examples": len(records),
        "utility_summary": {
            "minimum": min(utility_values),
            "maximum": max(utility_values),
            "mean": float(np.mean(utility_values)),
            "standard_deviation": float(np.std(utility_values)),
            "informative_counts": informative,
        },
        "one_step_validation": one_step_metrics,
        "gate": gate,
        "validity": validity,
        "raw_utility_evidence": raw_evidence,
        "gpu_hours_total": float(m1["gpu_hours"]) + float(raw_evidence["gpu_hours"]),
        "gpu_telemetry_path": os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH"),
        "protected_data_used": False,
        "full_m13_authorized": passed,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_path, result)
    if not passed:
        return result
    checkpoint = create(
        "V32-CP04_UTILITY_GATE_VALID",
        "PASS",
        "Adapter-only gradient alignment was informative, predicted measured one-step "
        "ground-truth loss improvement, and supported a G-U3 teacher-informed deployable gate "
        "above all predeclared validity thresholds without ground-truth gate features.",
        ["v32_m1_bridge", "gradient_utility", "one_step_validation", "g_u3_gate"],
        "V32-CP05_LONG_HORIZON_READY",
        [
            m1_config_path,
            utility_config_path,
            gate_contract_path,
            utility_contract_path,
            output_path,
            predictions_path,
        ],
        {
            "critical_metrics_available": [
                "utility_informativeness",
                "one_step_spearman",
                "one_step_sign_agreement",
                "gate_spearman",
                "harmful_update_rejection",
            ],
            "gpu_hours_total": result["gpu_hours_total"],
            "raw_evidence_hashes": {
                raw_evidence["path"]: raw_evidence["sha256"],
                gate["model_path"]: gate["model_sha256"],
            },
            "m13_information_class": gate["information_class"],
            "teacher_query_saving_claim_allowed": False,
            "full_m13_authorized": True,
            "protected_data_used": False,
        },
    )
    errors = validate(checkpoint)
    if errors:
        raise RuntimeError(f"V32-CP04 checkpoint validation failed: {errors}")
    return {**result, "checkpoint_path": str(checkpoint)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1-config", type=Path, default=Path("configs/v3.2/train/m1_bridge.yaml"))
    parser.add_argument(
        "--utility-config", type=Path, default=Path("configs/v3.2/gate/utility.yaml")
    )
    parser.add_argument(
        "--gate-contract", type=Path, default=Path("research/v3.2/GATE_CONTRACT.yaml")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/v3.2/utility/qualification.json")
    )
    args = parser.parse_args(argv)
    result = run(args.m1_config, args.utility_config, args.gate_contract, args.output)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
