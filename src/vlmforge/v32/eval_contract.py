from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import yaml

from vlmforge.io import append_jsonl, atomic_write_json, canonical_sha256, sha256_file
from vlmforge.paths import repo_root
from vlmforge.v32.checkpoints import create, validate
from vlmforge.v32.identity import evidence_root, identity, repository_root

STUDENT_PATH = Path("/home/bjw-0/vlm-forge-heavy/models/Qwen3-VL-2B-Instruct-89644892")
STUDENT_MANIFEST = Path("artifacts/backend/qwen3_vl/student_manifest.json")


def render_prompt(question: str, options: list[str], labels: str) -> str:
    if len(options) < 2 or len(options) > len(labels):
        raise ValueError(f"Invalid option count: {len(options)}")
    labeled = "\n".join(f"{labels[index]}. {option}" for index, option in enumerate(options))
    return (
        "Select the best answer to the multiple-choice question.\n\n"
        f"{question}\n{labeled}\n\n"
        "Respond with only the letter of the correct option."
    )


def choose(scores: list[float]) -> tuple[int, bool]:
    if len(scores) < 2 or not all(math.isfinite(value) for value in scores):
        raise ValueError("Option scores must contain at least two finite values")
    maximum = max(scores)
    winners = [index for index, value in enumerate(scores) if value == maximum]
    return winners[0], len(winners) > 1


def _candidate_ids(tokenizer: Any, label: str) -> list[int]:
    token_ids = tokenizer(label, add_special_tokens=False)["input_ids"]
    if not token_ids:
        raise RuntimeError(f"Candidate label produced no tokens: {label}")
    return [int(value) for value in token_ids]


def _prompt_inputs(processor: Any, prompt: str) -> dict[str, Any]:
    messages = [{"role": "user", "content": prompt}]
    values = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return dict(values)


def score_options(
    model: Any,
    processor: Any,
    question: str,
    options: list[str],
    labels: str,
    batch_size: int,
) -> dict[str, Any]:
    import torch

    if batch_size < 1:
        raise ValueError(batch_size)
    prompt = render_prompt(question, options, labels)
    base = _prompt_inputs(processor, prompt)
    if base["input_ids"].shape[0] != 1:
        raise RuntimeError("Expected one prompt row")
    prompt_length = int(base["input_ids"].shape[1])
    candidates = [
        _candidate_ids(processor.tokenizer, labels[index]) for index in range(len(options))
    ]
    scores: list[float] = []
    token_scores: list[list[float]] = []
    with torch.inference_mode():
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            maximum_candidate_length = max(len(candidate_ids) for candidate_ids in chunk)
            rows: list[Any] = []
            masks: list[Any] = []
            for candidate_ids in chunk:
                padding = maximum_candidate_length - len(candidate_ids)
                rows.append(
                    torch.cat(
                        [
                            base["input_ids"][0],
                            torch.tensor(candidate_ids, dtype=base["input_ids"].dtype),
                            torch.full(
                                (padding,),
                                int(processor.tokenizer.pad_token_id),
                                dtype=base["input_ids"].dtype,
                            ),
                        ]
                    )
                )
                masks.append(
                    torch.cat(
                        [
                            base["attention_mask"][0],
                            torch.ones(len(candidate_ids), dtype=base["attention_mask"].dtype),
                            torch.zeros(padding, dtype=base["attention_mask"].dtype),
                        ]
                    )
                )
            inputs: dict[str, Any] = {
                "input_ids": torch.stack(rows).to("cuda:0"),
                "attention_mask": torch.stack(masks).to("cuda:0"),
            }
            for key in ("token_type_ids", "mm_token_type_ids"):
                if key in base:
                    extension = torch.zeros(
                        (len(chunk), maximum_candidate_length), dtype=base[key].dtype
                    )
                    inputs[key] = torch.cat([base[key].repeat(len(chunk), 1), extension], dim=1).to(
                        "cuda:0"
                    )
            output = model(**inputs, use_cache=False)
            log_probabilities = torch.log_softmax(output.logits.float(), dim=-1)
            for row_index, candidate in enumerate(chunk):
                log_scores: list[float] = []
                for token_index, token_id in enumerate(candidate):
                    position = prompt_length + token_index - 1
                    log_scores.append(float(log_probabilities[row_index, position, token_id].cpu()))
                token_scores.append(log_scores)
                scores.append(float(sum(log_scores) / len(log_scores)))
    prediction, tied = choose(scores)
    return {
        "prompt": prompt,
        "prompt_sha256": canonical_sha256(prompt),
        "candidate_token_ids": candidates,
        "candidate_token_log_probabilities": token_scores,
        "normalized_option_scores": scores,
        "prediction_index": prediction,
        "prediction_label": labels[prediction],
        "tie": tied,
        "batch_size": batch_size,
    }


def _max_abs_difference(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Score vector lengths differ")
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def _synthetic_cpu_gpu_parity() -> dict[str, Any]:
    import torch

    logits = torch.tensor([[0.25, -0.5, 1.75, 0.0], [1.0, 0.75, -1.0, 0.5]], dtype=torch.float32)
    targets = torch.tensor([2, 0], dtype=torch.long)
    cpu = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
    gpu = (
        torch.log_softmax(logits.to("cuda:0"), dim=-1)
        .gather(1, targets.to("cuda:0")[:, None])
        .squeeze(1)
        .cpu()
    )
    difference = float(torch.max(torch.abs(cpu - gpu)))
    return {
        "method": "synthetic_float32_log_softmax_gather",
        "maximum_absolute_difference": difference,
        "cpu_values": cpu.tolist(),
        "gpu_values": gpu.tolist(),
    }


def _latest_cp00() -> dict[str, Any]:
    paths = sorted((repository_root() / "checkpoints").glob("V32-CP00_BASELINE_ARCHIVED_attempt_*"))
    if not paths:
        raise RuntimeError("V32-CP01 requires V32-CP00 PASS")
    if validate(paths[-1]):
        raise RuntimeError("V32-CP00 checkpoint hash validation failed")
    record = json.loads((paths[-1] / "checkpoint.json").read_text(encoding="utf-8"))
    if record["decision"] != "PASS" or record["protocol_id"] != identity()["protocol_id"]:
        raise RuntimeError("V32-CP00 identity or decision mismatch")
    return cast(dict[str, Any], record)


def qualify(config_path: Path, fixtures_path: Path, output_path: Path) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _latest_cp00()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; model evaluation CPU fallback is prohibited")
    protocol = identity()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    fixtures_document = json.loads(fixtures_path.read_text(encoding="utf-8"))
    if fixtures_document.get("contains_v3_1_protected_outputs") is not False:
        raise RuntimeError("Evaluator fixtures must explicitly exclude V3.1 protected outputs")
    fixtures = fixtures_document["fixtures"]
    labels = str(config["prompt"]["labels"])
    started_at = datetime.now(timezone.utc)
    processor = AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
        STUDENT_PATH, local_files_only=True
    )
    dtype_name = str(config["runtime"]["dtype"])
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}.get(dtype_name)
    if dtype is None:
        raise RuntimeError(f"Unsupported evaluator dtype: {dtype_name}")
    model = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH,
        dtype=dtype,
        device_map={"": 0},
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()  # type: ignore[no-untyped-call]
    torch.cuda.reset_peak_memory_stats(0)
    raw_directory = evidence_root() / "eval_contract"
    raw_path = raw_directory / "raw_scores.jsonl"
    if raw_path.exists():
        prior_attempts = sorted(raw_directory.glob("raw_scores_attempt_*.jsonl"))
        raw_path = raw_directory / f"raw_scores_attempt_{len(prior_attempts) + 2:02d}.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raise RuntimeError(f"Immutable raw evaluator evidence already exists: {raw_path}")

    records: list[dict[str, Any]] = []
    repeat_score_differences: list[float] = []
    batch_score_differences: list[float] = []
    original_correct: list[bool] = []
    permuted_correct: list[bool] = []
    semantic_agreement: list[bool] = []
    leakage_failures: list[str] = []
    started = time.perf_counter()
    for fixture in fixtures:
        question = str(fixture["question"])
        options = [str(value) for value in fixture["options"]]
        correct_index = int(fixture["correct_index"])
        first = score_options(model, processor, question, options, labels, batch_size=4)
        repeated = score_options(model, processor, question, options, labels, batch_size=4)
        singleton = score_options(model, processor, question, options, labels, batch_size=1)
        reversed_options = list(reversed(options))
        reversed_correct_index = len(options) - 1 - correct_index
        permuted = score_options(model, processor, question, reversed_options, labels, batch_size=4)
        repeat_difference = _max_abs_difference(
            first["normalized_option_scores"], repeated["normalized_option_scores"]
        )
        batch_difference = _max_abs_difference(
            first["normalized_option_scores"], singleton["normalized_option_scores"]
        )
        first_content = options[first["prediction_index"]]
        permuted_content = reversed_options[permuted["prediction_index"]]
        original_correct.append(first["prediction_index"] == correct_index)
        permuted_correct.append(permuted["prediction_index"] == reversed_correct_index)
        semantic_agreement.append(first_content == permuted_content)
        repeat_score_differences.append(repeat_difference)
        batch_score_differences.append(batch_difference)
        prompt = str(first["prompt"])
        if "correct_index" in prompt or "answer_key" in prompt or "ground_truth" in prompt:
            leakage_failures.append(str(fixture["fixture_id"]))
        record = {
            "protocol_id": protocol["protocol_id"],
            "experiment_id": "V32-CP01-EVAL-CONTRACT",
            "evidence_class": "MEASURED",
            "fixture_id": fixture["fixture_id"],
            "dataset_shape": fixture["dataset_shape"],
            "correct_index": correct_index,
            "original": first,
            "repeat": repeated,
            "batch_size_one": singleton,
            "reversed": permuted,
            "reversed_correct_index": reversed_correct_index,
            "repeat_max_abs_difference": repeat_difference,
            "batch_max_abs_difference": batch_difference,
            "semantic_choice_order_agreement": first_content == permuted_content,
            "original_correct": first["prediction_index"] == correct_index,
            "reversed_correct": permuted["prediction_index"] == reversed_correct_index,
            "parser_invoked": False,
            "answer_key_metadata_rendered": False,
        }
        append_jsonl(raw_path, record)
        records.append(record)

    parity = _synthetic_cpu_gpu_parity()
    elapsed = time.perf_counter() - started
    peak_allocated = int(torch.cuda.max_memory_allocated(0))
    peak_reserved = int(torch.cuda.max_memory_reserved(0))
    device_name = torch.cuda.get_device_name(0)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    ended_at = datetime.now(timezone.utc)

    known_accuracy = sum(original_correct + permuted_correct) / (
        len(original_correct) + len(permuted_correct)
    )
    choice_order_agreement = sum(semantic_agreement) / len(semantic_agreement)
    rules = config["qualification"]
    validity = {
        "deterministic_repeatability": max(repeat_score_differences)
        <= float(rules["deterministic_score_tolerance"]),
        "batch_size_invariance": max(batch_score_differences)
        <= float(rules["batch_score_tolerance"]),
        "known_fixture_sanity": known_accuracy >= float(rules["minimum_known_fixture_accuracy"]),
        "choice_order_behavior": choice_order_agreement
        >= float(rules["minimum_choice_order_semantic_agreement"]),
        "no_answer_leakage": not leakage_failures,
        "parser_independence": all(not record["parser_invoked"] for record in records),
        "cpu_gpu_scoring_kernel_parity": parity["maximum_absolute_difference"]
        <= float(rules["cpu_gpu_parity_tolerance"]),
        "all_scores_finite": all(
            math.isfinite(score)
            for record in records
            for section in ("original", "repeat", "batch_size_one", "reversed")
            for score in record[section]["normalized_option_scores"]
        ),
        "v3_1_protected_outputs_not_used": True,
        "cuda_model_execution": True,
    }
    passed = all(validity.values())
    result: dict[str, Any] = {
        "schema_version": 1,
        "evidence_class": "MEASURED",
        "status": "PASS" if passed else "ITERATE",
        "checkpoint_gate": "V32-CP01_EVAL_CONTRACT_VALID",
        "protocol_id": protocol["protocol_id"],
        "contract_id": config["contract_id"],
        "timestamp_start": started_at.isoformat(),
        "timestamp_end": ended_at.isoformat(),
        "elapsed_seconds": elapsed,
        "device": "cuda:0",
        "device_name": device_name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model_path": str(STUDENT_PATH),
        "model_revision": config["runtime"]["revision"],
        "model_manifest_sha256": sha256_file(repo_root() / STUDENT_MANIFEST),
        "contract_sha256": sha256_file(config_path),
        "fixtures_sha256": sha256_file(fixtures_path),
        "fixtures": len(fixtures),
        "known_fixture_accuracy_original_and_reversed": known_accuracy,
        "choice_order_semantic_agreement": choice_order_agreement,
        "maximum_repeat_score_difference": max(repeat_score_differences),
        "maximum_batch_score_difference": max(batch_score_differences),
        "cpu_gpu_parity": parity,
        "leakage_failures": leakage_failures,
        "parser_invocations": 0,
        "validity": validity,
        "raw_scores_path": str(raw_path),
        "raw_scores_sha256": sha256_file(raw_path),
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "gpu_telemetry_path": os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH"),
        "scientific_interpretation": (
            "The contract validates deterministic likelihood-based selection on bounded "
            "development fixtures. It does not establish MMLU or ARC model capability."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        prior = json.loads(output_path.read_text(encoding="utf-8"))
        prior_attempts = sorted(output_path.parent.glob("qualification_attempt_*.json"))
        preserved = output_path.parent / f"qualification_attempt_{len(prior_attempts) + 1:02d}.json"
        atomic_write_json(preserved, prior)
    atomic_write_json(output_path, result)
    if not passed:
        return result
    checkpoint = create(
        "V32-CP01_EVAL_CONTRACT_VALID",
        "PASS",
        "Frozen conditional option-log-likelihood evaluation passed repeatability, "
        "choice-order, leakage, batch-invariance, parser-independence, sanity, finite-score, "
        "and bounded CPU/GPU kernel parity requirements.",
        ["multiple_choice_contract", "cuda_evaluator_qualification"],
        "V32-CP02_DATA_UTILITY_READY",
        [config_path, fixtures_path, output_path],
        {
            "critical_metrics_available": [
                "known_fixture_accuracy",
                "choice_order_semantic_agreement",
                "batch_invariance",
                "parser_independence",
            ],
            "gpu_hours_total": elapsed / 3600,
            "gpu_telemetry_path": result["gpu_telemetry_path"],
            "raw_evidence_hashes": {str(raw_path): result["raw_scores_sha256"]},
            "model_training_performed": False,
        },
    )
    errors = validate(checkpoint)
    if errors:
        raise RuntimeError(f"V32-CP01 checkpoint validation failed: {errors}")
    result["checkpoint_path"] = str(checkpoint)
    return result


def finalize_existing(config_path: Path, fixtures_path: Path, output_path: Path) -> dict[str, Any]:
    _latest_cp00()
    result = json.loads(output_path.read_text(encoding="utf-8"))
    protocol = identity()
    raw_path = Path(result["raw_scores_path"])
    requirements = {
        "qualification_pass": result["status"] == "PASS",
        "all_validity_checks_pass": all(result["validity"].values()),
        "protocol_identity_matches": result["protocol_id"] == protocol["protocol_id"],
        "contract_hash_matches": result["contract_sha256"] == sha256_file(config_path),
        "fixtures_hash_matches": result["fixtures_sha256"] == sha256_file(fixtures_path),
        "raw_evidence_exists": raw_path.is_file(),
        "raw_evidence_hash_matches": raw_path.is_file()
        and result["raw_scores_sha256"] == sha256_file(raw_path),
        "cuda_execution_recorded": result["device"] == "cuda:0",
        "telemetry_recorded": bool(result["gpu_telemetry_path"])
        and Path(result["gpu_telemetry_path"]).is_file(),
    }
    if not all(requirements.values()):
        raise RuntimeError(f"Cannot finalize V32-CP01: {requirements}")
    existing = sorted(
        (repository_root() / "checkpoints").glob("V32-CP01_EVAL_CONTRACT_VALID_attempt_*")
    )
    if existing:
        raise RuntimeError(f"V32-CP01 already exists: {existing[-1]}")
    checkpoint = create(
        "V32-CP01_EVAL_CONTRACT_VALID",
        "PASS",
        "Frozen FP32 conditional option-log-likelihood evaluation passed repeatability, "
        "choice-order, leakage, batch-invariance, parser-independence, sanity, finite-score, "
        "and bounded CPU/GPU kernel parity requirements.",
        ["multiple_choice_contract", "cuda_evaluator_qualification"],
        "V32-CP02_DATA_UTILITY_READY",
        [config_path, fixtures_path, output_path],
        {
            "critical_metrics_available": [
                "known_fixture_accuracy",
                "choice_order_semantic_agreement",
                "batch_invariance",
                "parser_independence",
            ],
            "gpu_hours_total": float(result["elapsed_seconds"]) / 3600,
            "gpu_telemetry_path": result["gpu_telemetry_path"],
            "raw_evidence_hashes": {str(raw_path): result["raw_scores_sha256"]},
            "model_training_performed": False,
            "control_plane_recovery": (
                "Checkpoint finalized from hash-verified measured output after a relative-path "
                "normalization defect; GPU inference was not rerun."
            ),
            "finalization_requirements": requirements,
        },
    )
    errors = validate(checkpoint)
    if errors:
        raise RuntimeError(f"V32-CP01 checkpoint validation failed: {errors}")
    return {**result, "checkpoint_path": str(checkpoint), "finalized_existing": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("research/v3.2/EVAL_CONTRACT.yaml"))
    parser.add_argument("--fixtures", type=Path, default=Path("research/v3.2/eval_fixtures.json"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/v3.2/eval_contract/qualification.json"),
    )
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args(argv)
    result = (
        finalize_existing(args.config, args.fixtures, args.output)
        if args.finalize_existing
        else qualify(args.config, args.fixtures, args.output)
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
