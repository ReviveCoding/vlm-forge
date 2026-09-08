from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import yaml

from vlmforge.io import append_jsonl, canonical_sha256, sha256_file
from vlmforge.v32.stochastic import (
    STUDENT_PATH,
    _adapter_hash,
    _jsd,
    _load_teacher,
    _processor,
    _prompt,
    _rng_hash,
    _rollout,
    _set_seed,
    _trainable_hash,
)
from vlmforge.v32.utility import (
    _answer_inputs,
    _distribution_features,
    _gradient_metrics,
    _gradients,
    _ground_truth_loss,
)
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


def frame_and_mapping() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    pointer = read(ART / "data/DEVELOPMENT.json")
    path = Path(pointer["path"])
    for name, key in [
        ("rows.parquet", "rows_sha256"),
        ("NEIGHBORHOODS.json", "neighborhoods_sha256"),
    ]:
        if sha256_file(path / name) != pointer[key]:
            raise RuntimeError(f"Data identity mismatch: {name}")
    frame = pd.read_parquet(path / "rows.parquet")
    for row in frame.itertuples():
        if sha256_file(Path(str(row.image_path))) != row.image_sha256:
            raise RuntimeError(f"Image changed: {row.example_id}")
    return frame, list(read(path / "NEIGHBORHOODS.json")["mappings"])


def bridge(frame: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    directory = heavy() / "runs/bridge"
    if (directory / "result.json").exists():
        result = read(directory / "result.json")
        if _adapter_hash(Path(result["adapter_path"])) != result["adapter_hash"]:
            raise RuntimeError("Bridge adapter hash changed")
        return result
    if directory.exists():
        raise RuntimeError(
            "Partial bridge requires explicit recovery audit; preserve prior attempt"
        )
    directory.mkdir(parents=True)
    settings = config["bridge"]
    _set_seed(settings["seed"])
    rng_before = _rng_hash()
    model: Any = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    lora = settings["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["targets"],
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    processor = _processor(config["image_max_pixels"])
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings["learning_rate"])
    rows = frame[frame.split_role == "v33_bridge"].reset_index(drop=True)
    order = list(range(len(rows)))
    random.Random(settings["seed"]).shuffle(order)
    trajectory = []
    started = time.perf_counter()
    for step, index in enumerate(order[: settings["steps"]]):
        optimizer.zero_grad(set_to_none=True)
        inputs, answer, length = _answer_inputs(processor, rows.iloc[index])
        loss: Any = _ground_truth_loss(model, inputs, answer, length)
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(params, 10))
        optimizer.step()
        if not math.isfinite(float(loss)) or not math.isfinite(norm):
            raise RuntimeError("Nonfinite bridge update")
        record = {
            **identity(),
            "step": step,
            "example_id": str(rows.iloc[index].example_id),
            "loss": float(loss.detach()),
            "gradient_norm": norm,
            "timestamp": now(),
        }
        append_jsonl(directory / "trajectory.jsonl", record)
        trajectory.append(record)
        if (step + 1) % 16 == 0:
            recovery = directory / f"recovery_step_{step + 1:04d}"
            model.save_pretrained(recovery / "adapter")
            torch.save(
                {
                    "optimizer": optimizer.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(),
                    "step": step + 1,
                    "python_rng": random.getstate(),
                    "numpy_rng": np.random.get_state(),
                },
                recovery / "training_state.pt",
            )
            write_once(
                recovery / "CHECKPOINT_MANIFEST.json",
                {
                    **identity(),
                    "step": step + 1,
                    "adapter_hash": _adapter_hash(recovery / "adapter"),
                    "state_sha256": sha256_file(recovery / "training_state.pt"),
                    "resume_semantics": "state_retained_full_resume_not_yet_qualified",
                },
            )
            print(f"Bridge {step + 1}/{settings['steps']}", flush=True)
        del inputs, answer, loss
    adapter = directory / "final_adapter"
    model.save_pretrained(adapter)
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "adapter_path": str(adapter),
        "adapter_hash": _adapter_hash(adapter),
        "optimizer_steps": settings["steps"],
        "seed": settings["seed"],
        "initial_rng": rng_before,
        "final_rng": _rng_hash(),
        "data_order_hash": canonical_sha256([str(rows.iloc[i].example_id) for i in order]),
        "trajectory_sha256": sha256_file(directory / "trajectory.jsonl"),
        "elapsed_seconds": time.perf_counter() - started,
        "protected_data_accessed": False,
    }
    write_once(directory / "result.json", result)
    del model, optimizer, params
    gc.collect()
    torch.cuda.empty_cache()
    return result


def validate_prefix(
    records: list[dict[str, Any]],
    mapping: list[dict[str, Any]],
    adapter_hash: str,
    protocol_id: str,
) -> None:
    if len(records) > len(mapping):
        raise RuntimeError("Utility prefix too long")
    prior = "GENESIS"
    for record, item in zip(records, mapping, strict=False):
        if (
            record["candidate_id"] != item["candidate_id"]
            or record["neighborhood_hash"] != item["neighborhood_hash"]
            or record["base_adapter_hash"] != adapter_hash
            or record["protocol_id"] != protocol_id
            or record["previous_record_hash"] != prior
        ):
            raise RuntimeError("Utility prefix identity/order/chain mismatch")
        payload = {key: value for key, value in record.items() if key != "record_hash"}
        if canonical_sha256(payload) != record["record_hash"]:
            raise RuntimeError("Utility record mutated")
        prior = record["record_hash"]


def restore(parameters: list[Any], base: list[Any]) -> None:
    import torch

    with torch.no_grad():
        for p, b in zip(parameters, base, strict=True):
            p.copy_(b)


def finite_tree(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, list):
        return all(finite_tree(item) for item in value)
    return True


def losses(model: Any, processor: Any, indexed: pd.DataFrame, ids: list[str]) -> list[float]:
    import torch

    values = []
    with torch.no_grad():
        for eid in ids:
            inputs, answer, length = _answer_inputs(processor, indexed.loc[eid])
            loss = _ground_truth_loss(model, inputs, answer, length)
            values.append(float(loss))
            del inputs, answer, loss
    return values


def measure(
    frame: pd.DataFrame,
    mapping: list[dict[str, Any]],
    base_record: dict[str, Any],
    config: dict[str, Any],
    limit: int | None,
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    target = yaml.safe_load((ROOT / "research/v3.3/UTILITY_TARGET.yaml").read_text())
    directory = heavy() / "utility"
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "direct_utility.jsonl"
    records = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    validate_prefix(records, mapping, base_record["adapter_hash"], identity()["protocol_id"])
    if len(records) == len(mapping):
        return
    if records and not (directory / "RECOVERY_QUALIFIED.json").exists():
        raise RuntimeError("Partial resume has not been qualified")
    model: Any = AutoModelForImageTextToText.from_pretrained(
        STUDENT_PATH, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    model = PeftModel.from_pretrained(model, base_record["adapter_path"], is_trainable=True)
    model.eval()
    teacher = _load_teacher()
    processor = _processor(config["image_max_pixels"])
    params = [p for p in model.parameters() if p.requires_grad]
    if any(p.dtype != torch.float32 for p in params):
        raise RuntimeError("Utility contract requires fp32 adapter parameters")
    base = [p.detach().clone() for p in params]
    base_state_hash = _trainable_hash(model)
    indexed = frame.set_index("example_id", drop=False)
    start_count = len(records)
    stop = len(mapping) if limit is None else min(len(mapping), start_count + limit)
    for index in range(start_count, stop):
        storage()
        _set_seed(33033000 + index)
        restore(params, base)
        model.zero_grad(set_to_none=True)
        item = mapping[index]
        row = indexed.loc[item["candidate_id"]]
        started = time.perf_counter()
        before = losses(model, processor, indexed, item["neighborhood_ids"])
        if index == 0:
            repeated = losses(model, processor, indexed, item["neighborhood_ids"])
            if before != repeated:
                raise RuntimeError("Nonrepeatable heldout baseline losses")
        inputs = _prompt(processor, row)
        completion, full = _rollout(model, inputs, config["max_completion_tokens"])
        full = {k: v.clone() for k, v in full.items()}
        length = inputs["input_ids"].shape[1]
        with torch.no_grad():
            teacher_logits = teacher(**full, use_cache=False).logits[:, length - 1 : -1, :].detach()
        student_logits = model(**full, use_cache=False).logits[:, length - 1 : -1, :]
        if (
            student_logits.shape != teacher_logits.shape
            or student_logits.shape[1] != completion.shape[1]
        ):
            raise RuntimeError("Current-policy KD token alignment mismatch")
        features: dict[str, Any] = dict(_distribution_features(student_logits, teacher_logits))
        kd: Any = _jsd(student_logits, teacher_logits, 0.5)
        kd.backward()
        gradient = _gradients(params)
        norm = math.sqrt(sum(float(g.square().sum()) for g in gradient))
        kd_value = float(kd.detach())
        logits_dir = directory / "logits"
        logits_dir.mkdir(exist_ok=True)
        logits_path = logits_dir / f"{index:04d}.pt"
        if logits_path.exists():
            # A recordless file may be left by interruption; never overwrite it.
            logits_path = logits_dir / f"{index:04d}-retry-{time.time_ns()}.pt"
        torch.save(
            {
                "student": student_logits.detach().cpu(),
                "teacher": teacher_logits.cpu(),
                "tokens": completion.cpu(),
                "protocol_id": identity()["protocol_id"],
                "policy_hash": base_state_hash,
            },
            logits_path,
        )
        del kd, student_logits, teacher_logits, full
        model.zero_grad(set_to_none=True)
        gt_inputs, answer, gt_length = _answer_inputs(processor, row)
        gt: Any = _ground_truth_loss(model, gt_inputs, answer, gt_length)
        gt.backward()
        gt_gradient = _gradients(params)
        cosine, _, _, projection = _gradient_metrics(gradient, gt_gradient)
        features.update(
            gradient_alignment=cosine,
            gradient_projection=projection,
            ground_truth_loss=float(gt.detach()),
            task_family=str(row.task_family),
            difficulty=str(row.difficulty),
            completion_length=int(completion.shape[1]),
        )
        del gt, gt_inputs, answer, gt_gradient
        model.zero_grad(set_to_none=True)
        # B-U2 diagnostic is teacher greedy-answer correctness, never a deployable input.
        with torch.no_grad():
            generated = teacher.generate(
                **{k: v.to("cuda:0") for k, v in inputs.items()}, do_sample=False, max_new_tokens=16
            )
        teacher_text = processor.tokenizer.decode(generated[0, length:], skip_special_tokens=True)
        teacher_correct = teacher_text.strip().lower() == str(row.answer).strip().lower()
        scales = {}
        for name in ["eta_small", "eta_reference"]:
            restore(params, base)
            eta = float(target[name])
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("Absent or nonfinite KD gradient")
            with torch.no_grad():
                for p, g in zip(params, gradient, strict=True):
                    p.add_(g, alpha=-eta / norm)
            actual_norm = math.sqrt(
                sum(float((p - b).square().sum()) for p, b in zip(params, base, strict=True))
            )
            after = losses(model, processor, indexed, item["neighborhood_ids"])
            utility = float(np.mean(np.array(before) - np.array(after)))
            deltas = np.array(before) - np.array(after)
            same_task = np.array(
                [
                    indexed.loc[eid].task_family == row.task_family
                    for eid in item["neighborhood_ids"]
                ]
            )
            scales[name] = {
                "eta": eta,
                "pre_losses": before,
                "post_losses": after,
                "u_local": utility,
                "u_task": float(np.mean(deltas[same_task])) if same_task.any() else None,
                "u_other_families": float(np.mean(deltas[~same_task])),
                "same_task_neighbors": int(same_task.sum()),
                "update_norm": actual_norm,
                "mean_confidence_delta": float(
                    np.mean(np.exp(-np.array(after)) - np.exp(-np.array(before)))
                ),
            }
        restore(params, base)
        if _trainable_hash(model) != base_state_hash:
            raise RuntimeError("Adapter restore failed")
        if index == 0:
            if losses(model, processor, indexed, item["neighborhood_ids"]) != before:
                raise RuntimeError("Post-perturbation restoration changed heldout baseline")
            write_once(
                directory / "RECOVERY_QUALIFIED.json",
                {
                    **identity(),
                    "base_state_hash": base_state_hash,
                    "exact_pre_post_restore_loss_replay": True,
                    "per_candidate_rng_reset": True,
                    "prefix_chain_test_required": True,
                    "scope": "candidate_boundary_resume_only",
                    "timestamp": now(),
                },
            )
        record = {
            **identity(),
            "evidence_class": "MEASURED",
            **item,
            "base_adapter_hash": base_record["adapter_hash"],
            "base_state_hash": base_state_hash,
            "candidate_seed": 33033000 + index,
            "scales": scales,
            "kd_loss": kd_value,
            "kd_gradient_norm": norm,
            "features": features,
            "teacher_text": teacher_text,
            "teacher_correct_diagnostic": teacher_correct,
            "rollout_token_ids": completion.cpu().tolist(),
            "logits_path": str(logits_path),
            "logits_sha256": sha256_file(logits_path),
            "timestamp": now(),
            "elapsed_seconds": time.perf_counter() - started,
            "gpu_telemetry": os.environ["VLMFORGE_GPU_TELEMETRY_PATH"],
            "previous_record_hash": records[-1]["record_hash"] if records else "GENESIS",
        }
        if not finite_tree(record):
            raise RuntimeError("Nonfinite utility record; candidate cannot enter valid evidence")
        record["record_hash"] = canonical_sha256(record)
        append_jsonl(raw, record)
        records.append(record)
        print(
            json.dumps(
                {
                    "utility_progress": len(records),
                    "total": len(mapping),
                    "seconds": record["elapsed_seconds"],
                }
            ),
            flush=True,
        )
        del gradient, completion, inputs, generated
    del model, teacher, params, base
    gc.collect()
    torch.cuda.empty_cache()


def analyze(mapping: list[dict[str, Any]], base: dict[str, Any]) -> None:
    directory = heavy() / "utility"
    raw = directory / "direct_utility.jsonl"
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    validate_prefix(records, mapping, base["adapter_hash"], identity()["protocol_id"])
    if len(records) != len(mapping):
        print(f"Partial utility evidence preserved: {len(records)}/{len(mapping)}")
        return
    for record in records:
        if sha256_file(Path(record["logits_path"])) != record["logits_sha256"]:
            raise RuntimeError("Logits evidence hash mismatch")
    target = yaml.safe_load((ROOT / "research/v3.3/UTILITY_TARGET.yaml").read_text())
    small = np.array([r["scales"]["eta_small"]["u_local"] for r in records])
    reference = np.array([r["scales"]["eta_reference"]["u_local"] for r in records])
    spearman = float(pd.Series(small).corr(pd.Series(reference), method="spearman"))
    signs = float(np.mean(np.sign(small) == np.sign(reference)))
    material = target["material_utility_absolute_threshold"]
    checks = {
        "valid_labels": len(records) >= target["minimum_labels"],
        "positive_mass": int((reference >= material).sum()) >= target["minimum_material_positive"],
        "harmful_mass": int((reference <= -material).sum()) >= target["minimum_material_harmful"],
        "scale_spearman": spearman >= target["minimum_scale_spearman"],
        "scale_sign_agreement": signs >= target["minimum_scale_sign_agreement"],
        "all_finite": bool(np.isfinite(small).all() and np.isfinite(reference).all()),
        "prefix_hash_replay": True,
        "raw_logits_hash_replay": True,
        "no_protected_access": not (heavy() / "protected").exists(),
    }
    frame = pd.DataFrame(
        [
            {
                "protocol_id": identity()["protocol_id"],
                "candidate_id": r["candidate_id"],
                "gate_split": r["gate_split"],
                "u_small": float(s),
                "u_reference": float(u),
                "raw_record_json": json.dumps(r, sort_keys=True),
            }
            for r, s, u in zip(records, small, reference, strict=True)
        ]
    )
    frame.to_parquet(directory / "canonical.parquet", index=False)
    con = duckdb.connect(str(directory / "canonical.duckdb"))
    con.execute("CREATE TABLE direct_utility AS SELECT * FROM frame")
    con.close()
    predictors = {}
    for key in [
        "student_entropy",
        "student_teacher_jsd",
        "gradient_alignment",
        "ground_truth_loss",
    ]:
        values = pd.Series([r["features"][key] for r in records])
        value = float(values.corr(pd.Series(reference), method="spearman"))
        predictors[key] = value if math.isfinite(value) else None
    teacher_corr = float(
        pd.Series([int(r["teacher_correct_diagnostic"]) for r in records]).corr(
            pd.Series(reference), method="spearman"
        )
    )
    predictors["teacher_correctness_diagnostic"] = (
        teacher_corr if math.isfinite(teacher_corr) else None
    )
    result = {
        **identity(),
        "evidence_class": "DERIVED",
        "checks": checks,
        "decision": "PASS" if all(checks.values()) else "SCIENTIFICALLY_VALID_NEGATIVE",
        "labels": len(records),
        "spearman_between_scales": spearman,
        "sign_agreement_between_scales": signs,
        "material_positive": int((reference >= material).sum()),
        "material_harmful": int((reference <= -material).sum()),
        "reference_summary": pd.Series(reference).describe().to_dict(),
        "small_summary": pd.Series(small).describe().to_dict(),
        "outlier_rate": float(
            np.mean(np.abs(reference) > 10 * max(float(np.median(np.abs(reference))), 1e-12))
        ),
        "scale_magnitude_ratio_median": float(
            np.median(np.abs(reference) / np.maximum(np.abs(small), 1e-12))
        ),
        "update_norms": {
            scale: pd.Series([r["scales"][scale]["update_norm"] for r in records])
            .describe()
            .to_dict()
            for scale in ["eta_small", "eta_reference"]
        },
        "baseline_spearman": predictors,
        "optional_baselines": "influence_and_reducible_holdout_loss_not_run_resource_priority",
        "raw_sha256": sha256_file(raw),
        "canonical_sha256": sha256_file(directory / "canonical.parquet"),
        "mapping_sha256": read(ART / "data/DEVELOPMENT.json")["neighborhoods_sha256"],
        "oracle_authorized": all(checks.values()),
        "protected_accessed": False,
    }
    path = ART / "utility/QUALIFICATION.json"
    write_once(path, result)
    checkpoint(
        "V33-CP02_DIRECT_UTILITY_TARGET_VALID",
        "PASS" if all(checks.values()) else "ITERATE",
        "Direct heldout counterfactual utility tested at both predeclared update magnitudes; "
        + (
            "oracle development authorized."
            if all(checks.values())
            else "target validity gate failed; oracle and learned gate are prohibited."
        ),
        [path, ART / "data/DEVELOPMENT.json", ROOT / "research/v3.3/UTILITY_TARGET.yaml"],
    )
    print(json.dumps(result, indent=2))


def main() -> None:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    require("V33-CP01")
    if read(ART / "data/INDEPENDENT_AUDIT.json")["status"] != "PASS":
        raise RuntimeError("Independent neighborhood replay required")
    if not args.analyze_only and (
        not torch.cuda.is_available() or not os.environ.get("VLMFORGE_GPU_TELEMETRY_PATH")
    ):
        raise RuntimeError("Reviewed CUDA wrapper required")
    frame, mapping = frame_and_mapping()
    config = yaml.safe_load((ROOT / "configs/v3.3/development.yaml").read_text())
    contract_paths = [
        ROOT / "research/v3.3" / name
        for name in [
            "UTILITY_TARGET.yaml",
            "UTILITY_NEIGHBORHOOD_CONTRACT.yaml",
            "ORACLE_CONTRACT.yaml",
        ]
    ]
    contract_paths += [
        ROOT / "configs/v3.3/development.yaml",
        Path(__file__),
        ROOT / "src/vlmforge/v33/data.py",
        ROOT / "src/vlmforge/v33/audit.py",
        ROOT / "src/vlmforge/v33/phase.py",
        ROOT / "src/vlmforge/v32/stochastic.py",
        ROOT / "src/vlmforge/v32/utility.py",
        ROOT / "src/vlmforge/v32/eval_contract.py",
        ROOT / "data/manifests/v3.3/FONT_LICENSE_SUPPLEMENT.yaml",
        ART / "data/INDEPENDENT_AUDIT.json",
    ]
    frozen = {str(p): sha256_file(p) for p in contract_paths}
    freeze_path = ART / "utility/PREMEASUREMENT_FREEZE.json"
    if freeze_path.exists():
        if read(freeze_path)["hashes"] != frozen:
            raise RuntimeError("Premeasurement scientific bytes changed")
    else:
        write_once(
            freeze_path,
            {
                **identity(),
                "hashes": frozen,
                "timestamp": now(),
                "mapping_sha256": read(ART / "data/DEVELOPMENT.json")["neighborhoods_sha256"],
            },
        )
    base = read(heavy() / "runs/bridge/result.json") if args.analyze_only else bridge(frame, config)
    if not args.analyze_only:
        measure(frame, mapping, base, config, args.limit)
    analyze(mapping, base)


if __name__ == "__main__":
    main()
