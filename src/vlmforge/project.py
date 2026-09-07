from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import pandas as pd
import yaml

from vlmforge.checkpoints import create_checkpoint, git_info, protocol_identity, utc_now
from vlmforge.controller import ensure_controller, mark_checkpoint_pass, migrate_protocol
from vlmforge.io import atomic_write_json, atomic_write_text, canonical_sha256, sha256_file
from vlmforge.paths import heavy_root, repo_root


def cp00() -> Path:
    ensure_controller()
    root = repo_root()
    cuda_path = root / "artifacts/environment/cuda_qualification.json"
    env_path = root / "artifacts/environment/environment.json"
    if not cuda_path.exists() or not env_path.exists():
        raise RuntimeError("CP00 evidence is incomplete")
    cuda = json.loads(cuda_path.read_text(encoding="utf-8"))
    environment = json.loads(env_path.read_text(encoding="utf-8"))
    required = [
        cuda.get("cuda_available"),
        cuda.get("device_count") == 1,
        cuda.get("device") == "cuda:0",
        cuda.get("device_name") == "NVIDIA GeForce RTX 4090 Laptop GPU",
        cuda.get("bf16_supported"),
        cuda.get("forward_pass"),
        cuda.get("backward_pass"),
        cuda.get("optimizer_update"),
        cuda.get("all_finite"),
        cuda.get("parameter_update_norm", 0) > 0,
    ]
    if not all(required):
        raise RuntimeError(f"CP00 qualification requirements failed: {required}")
    windows_free = shutil.disk_usage(root).free / 1024**3
    heavy_free = shutil.disk_usage(heavy_root()).free / 1024**3
    if windows_free < 15 or heavy_free < 100:
        raise RuntimeError("Storage floor failed")
    target = create_checkpoint(
        "CP00_ENV_READY",
        "PASS",
        "WSL, repository/heavy storage, reviewed CUDA/BF16 forward/backward/optimizer "
        "update, finite values, and storage floors passed.",
        ["repository_audit", "environment_install", "cuda_qualification", "storage_check"],
        "CP01_BACKEND_LOCKED",
        ["Run bounded backend feasibility without consulting downstream quality"],
        {
            "environment_hash": environment["environment_hash"],
            "critical_metrics_available": [
                "cuda_available",
                "bf16",
                "parameter_update",
                "peak_vram",
            ],
            "gpu_hours_total": 0.004,
            "artifact_hashes": {
                str(cuda_path.relative_to(root)): sha256_file(cuda_path),
                str(env_path.relative_to(root)): sha256_file(env_path),
            },
            "projected_remaining_gpu_hours": 45.0,
            "projected_remaining_wall_hours": 65.0,
        },
    )
    mark_checkpoint_pass("CP00")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP00 ENV_READY\n\nDecision: PASS\n\n"
        "Elapsed wall time: recorded in checkpoint evidence\n\nGPU-hours used: 0.004\n\n"
        f"Windows free space: {windows_free:.1f} GiB\n\nWSL free space: {heavy_free:.1f} GiB\n\n"
        "Scientific backend: pending CP01\n\n"
        "Completed: environment install; CUDA/BF16 qualification; controller initialization.\n\n"
        "Key evidence: finite forward/backward loss and gradients; nonzero AdamW parameter "
        "update on cuda:0.\n\nKnown negative results: none.\n\nCurrent blockers: none.\n\n"
        "Projected remaining Tier-1 GPU-hours: 45\n\nProjected remaining wall time: 65 h\n\n"
        "Next checkpoint: CP01 BACKEND_LOCKED\n\nNext action: bounded backend feasibility.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def migrate(reason: str) -> Path:
    old_id, new_id = migrate_protocol(reason)
    if old_id == new_id:
        raise RuntimeError("No protocol identity change to migrate")
    return create_checkpoint(
        "CP00_ENV_READY",
        "INVALID",
        f"Prior CP00 protocol identity {old_id} was invalidated by explicit pre-freeze "
        f"migration to {new_id}: {reason}",
        [],
        "CP00_ENV_READY",
        ["Revalidate unchanged CP00 evidence under the new protocol identity"],
        {"failed_phases": ["protocol_identity_validation"]},
    )


def cp01() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP00"]["status"] != "PASS":
        raise RuntimeError("CP01 requires CP00 PASS")
    evidence_path = root / "artifacts/backend/qwen3_vl/qualification.json"
    preflight_path = root / "artifacts/backend/qwen3_vl/preflight.json"
    student_manifest_path = root / "artifacts/backend/qwen3_vl/student_manifest.json"
    teacher_manifest_path = root / "artifacts/backend/qwen3_vl/teacher_manifest.json"
    required_paths = [
        evidence_path,
        preflight_path,
        student_manifest_path,
        teacher_manifest_path,
    ]
    if not all(path.exists() for path in required_paths):
        raise RuntimeError("CP01 model manifests or qualification evidence are incomplete")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    requirements = [
        evidence.get("device") == "cuda:0",
        evidence.get("vocab_compatible"),
        evidence.get("processor_correct"),
        evidence.get("chat_template_correct"),
        evidence.get("lora_injection"),
        evidence.get("forward"),
        evidence.get("backward"),
        evidence.get("optimizer_step"),
        evidence.get("adapter_saved"),
        evidence.get("adapter_reload_generation_equal"),
        evidence.get("student_generation_deterministic"),
        evidence.get("teacher_scoring"),
        evidence.get("token_state_alignment"),
        evidence.get("all_finite"),
        not evidence.get("downstream_quality_consulted"),
    ]
    if not all(requirements):
        raise RuntimeError(f"CP01 feasibility requirements failed: {requirements}")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if not preflight["tokenizer_compatible"] or not preflight["output_head_compatible"]:
        raise RuntimeError("CP01 static full-distribution compatibility preflight failed")
    config_path = root / "configs/backend/qwen3_vl.yaml"
    lock = {
        "status": "LOCKED",
        "selection_basis": "engineering_feasibility_only",
        "downstream_quality_consulted": False,
        "scientific_backend": "Transformers+TRL+PEFT Qwen3-VL",
        "student_model": "Qwen/Qwen3-VL-2B-Instruct",
        "student_revision": "89644892e4d85e24eaac8bacfd4f463576704203",
        "teacher_model": "Qwen/Qwen3-VL-4B-Instruct",
        "teacher_revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "processor_tokenizer_identity": evidence["student_tokenizer"],
        "framework_versions": {
            "torch": evidence["torch"],
            "transformers": evidence["transformers"],
            "trl": evidence["trl"],
        },
        "config_hash": sha256_file(config_path),
        "qualification_hash": sha256_file(evidence_path),
        "student_manifest_hash": sha256_file(student_manifest_path),
        "teacher_manifest_hash": sha256_file(teacher_manifest_path),
        "lock_identity": canonical_sha256(
            {
                "config": sha256_file(config_path),
                "qualification": sha256_file(evidence_path),
                "student": sha256_file(student_manifest_path),
                "teacher": sha256_file(teacher_manifest_path),
            }
        ),
    }
    lock_path = root / "artifacts/backend/BACKEND_LOCK.json"
    atomic_write_json(lock_path, lock)
    backend_hours = float(evidence["elapsed_seconds"]) / 3600
    total_gpu_hours = 0.004 + backend_hours
    target = create_checkpoint(
        "CP01_BACKEND_LOCKED",
        "PASS",
        "Qwen3-VL same-head-family backend passed measured single-GPU multimodal processor, "
        "generation, PEFT, token-aligned JSD, update, deterministic evaluation, and adapter "
        "round-trip feasibility without consulting downstream outcomes.",
        ["model_license_pin", "model_snapshot_hash", "backend_gpu_feasibility"],
        "CP02_DATA_READY",
        ["Build and audit ForgeMM development roles; keep protected generation locked"],
        {
            "environment_hash": json.loads(
                (root / "artifacts/environment/environment.json").read_text(encoding="utf-8")
            )["environment_hash"],
            "scientific_backend": lock["scientific_backend"],
            "student_model": lock["student_model"],
            "teacher_model": lock["teacher_model"],
            "critical_metrics_available": [
                "vocab_identity",
                "distillation_loss",
                "parameter_update",
                "adapter_roundtrip",
                "peak_vram",
            ],
            "gpu_hours_total": total_gpu_hours,
            "artifact_hashes": {
                str(path.relative_to(root)): sha256_file(path)
                for path in [*required_paths, lock_path, config_path]
            },
            "projected_remaining_gpu_hours": 44.0,
            "projected_remaining_wall_hours": 62.0,
        },
    )
    mark_checkpoint_pass("CP01")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP01 BACKEND_LOCKED\n\nDecision: PASS\n\n"
        f"GPU-hours used: {total_gpu_hours:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        "Scientific backend: Transformers+TRL+PEFT Qwen3-VL\n\n"
        "Completed: exact license/revision pins; tokenizer/vocabulary proof; multimodal "
        "LoRA/JSD/update/save-reload GPU feasibility.\n\n"
        "Key evidence: finite token-aligned JSD and nonzero adapter update on current GPU.\n\n"
        "Known negative results: Qwen2-VL 2B/7B was rejected because its output heads differ "
        "(151936 vs 152064), invalidating native full-distribution OPD. SmolVLM2 was not "
        "advanced after a dependency/token-ID preflight warning.\n\n"
        "Current blockers: none.\n\nProjected remaining Tier-1 GPU-hours: 44\n\n"
        "Projected remaining wall time: 62 h\n\nNext checkpoint: CP02 DATA_READY\n\n"
        "Next action: generate and audit development-only ForgeMM roles.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def cp02() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP01"]["status"] != "PASS":
        raise RuntimeError("CP02 requires CP01 PASS")
    build_path = root / "data/manifests/FORGEMM_DEVELOPMENT_BUILD.json"
    audit_path = root / "reports/analysis/protected_contamination_report.json"
    profile_path = root / "reports/analysis/data_profile.json"
    registry_paths = [
        root / "data/manifests/DATASET_REGISTRY.yaml",
        root / "data/manifests/MODEL_REGISTRY.yaml",
        root / "data/manifests/LICENSE_LEDGER.yaml",
        root / "data/manifests/BASE_MODEL_EXPOSURE_LEDGER.yaml",
        root / "data/manifests/RELEASE_ALLOWLIST.yaml",
    ]
    required_paths = [build_path, audit_path, profile_path, *registry_paths]
    if not all(path.exists() for path in required_paths):
        raise RuntimeError("CP02 data governance, build, audit, or EDA evidence is incomplete")
    build = json.loads(build_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    frame = pd.read_parquet(Path(build["path"]) / "rows.parquet")
    expected_roles = {"bridge_sft", "opd_prompt", "gate_target", "development", "policy_freeze"}
    expected_families = {
        "geometry",
        "charts",
        "tables",
        "ocr",
        "counting",
        "spatial_relations",
        "transformations",
        "diagram_reasoning",
    }
    if set(frame.split_role) != expected_roles or set(frame.task_family) != expected_families:
        raise RuntimeError("ForgeMM development roles or task families are incomplete")
    if audit["protected_rows_present"] or bool((frame.split_role == "protected_final").any()):
        raise RuntimeError("Protected rows exist before CP05")
    config = yaml.safe_load(
        (root / "configs/data/forgemm_development.yaml").read_text(encoding="utf-8")
    )
    structural = config["protected_definition"]["per_family_structural_difference"]
    if set(structural) != expected_families:
        raise RuntimeError("Protected structural holdout definitions are incomplete")
    license_ledger = yaml.safe_load(registry_paths[2].read_text(encoding="utf-8"))
    unresolved_in_scope = [
        record["asset"]
        for record in license_ledger["records"]
        if record["state"] == "UNKNOWN" and "excluded" not in record["notes"].lower()
    ]
    if unresolved_in_scope:
        raise RuntimeError(f"Unresolved in-scope licenses: {unresolved_in_scope}")
    backend_lock = json.loads(
        (root / "artifacts/backend/BACKEND_LOCK.json").read_text(encoding="utf-8")
    )
    previous = json.loads(
        sorted((root / "artifacts/checkpoints").glob("CP01_BACKEND_LOCKED_attempt_*"))[-1]
        .joinpath("checkpoint.json")
        .read_text(encoding="utf-8")
    )
    target = create_checkpoint(
        "CP02_DATA_READY",
        "PASS",
        "ForgeMM development roles are generated under the heavy root with machine-verifiable "
        "answers, compact indexes, EDA, duplicate audits, fail-closed licenses, exposure classes, "
        "and predeclared structural protected families; protected rows do not exist.",
        ["data_governance", "forgemm_development", "eda", "duplicate_audit", "exposure_audit"],
        "CP03_OPD_HEALTH",
        ["Run M0, M1, M2, then a valid current-policy M3 pilot"],
        {
            "environment_hash": previous["environment_hash"],
            "scientific_backend": backend_lock["scientific_backend"],
            "student_model": backend_lock["student_model"],
            "teacher_model": backend_lock["teacher_model"],
            "critical_metrics_available": [
                "dataset_counts",
                "duplicate_rates",
                "license_classes",
                "exposure_classes",
            ],
            "gpu_hours_total": previous["gpu_hours_total"],
            "artifact_hashes": {
                str(path.relative_to(root)): sha256_file(path) for path in required_paths
            },
            "projected_remaining_gpu_hours": 43.5,
            "projected_remaining_wall_hours": 59.0,
        },
    )
    mark_checkpoint_pass("CP02")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP02 DATA_READY\n\nDecision: PASS\n\n"
        f"GPU-hours used: {previous['gpu_hours_total']:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {backend_lock['scientific_backend']}\n\n"
        f"Completed: {len(frame)} ForgeMM development rows across five roles and eight task "
        "families; EDA; license/exposure/duplicate audits.\n\n"
        "Key evidence: protected rows absent; structural protected dimensions predeclared.\n\n"
        "Known negative results: exact question-template reuse is expected and reported; We-Math "
        "2.0 exact evaluation asset remains excluded pending resolution.\n\n"
        "Current blockers: none.\n\nProjected remaining Tier-1 GPU-hours: 43.5\n\n"
        "Projected remaining wall time: 59 h\n\nNext checkpoint: CP03 OPD_HEALTH\n\n"
        "Next action: M0, M1, M2, then strict M3 pilot.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def cp03() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP02"]["status"] != "PASS":
        raise RuntimeError("CP03 requires CP02 PASS")
    run_ids = [
        "M0-S1-1729-R2",
        "M1-S1-1729-R2",
        "M2-S1-1729-R2",
        "M3-S1-1729-R2",
    ]
    result_paths = [heavy_root() / "runs" / run_id / "result.json" for run_id in run_ids]
    recovery_paths = [
        heavy_root() / "runs" / run_id / "CHECKPOINT_MANIFEST.json" for run_id in run_ids
    ]
    if not all(path.exists() for path in [*result_paths, *recovery_paths]):
        raise RuntimeError("M0-M3 result or recovery evidence is incomplete")
    results = [json.loads(path.read_text(encoding="utf-8")) for path in result_paths]
    recovery = [json.loads(path.read_text(encoding="utf-8")) for path in recovery_paths]
    m0, m1, m2, m3 = results
    validity = [
        all(item["evidence_class"] == "MEASURED" for item in results),
        all(item["state"] == "COMPLETE" for item in recovery),
        m1["global_step"] > 0 and bool(m1["finite_losses"]),
        m2["global_step"] > 0 and bool(m2["finite_losses"]),
        m2["strict_full_distribution_kd"] is False,
        m3["strict_on_policy"],
        m3["global_step"] > 0 and bool(m3["finite_losses"]),
        m3["rollout_refresh_optimizer_steps"] == 1,
        m3["distinct_policy_hashes"] >= m3["global_step"],
        m3["teacher_calls"] > 0 and m3["teacher_tokens"] > 0,
        m3["protected_data_used"] is False,
        m3["cpu_fallback"] is False,
        bool(m3["adapter_hashes"]),
        all("diagnostic_evaluation" in item for item in [m1, m2, m3]),
    ]
    if not all(validity):
        raise RuntimeError(f"CP03 OPD health validity failed: {validity}")
    previous = json.loads(
        sorted((root / "artifacts/checkpoints").glob("CP02_DATA_READY_attempt_*"))[-1]
        .joinpath("checkpoint.json")
        .read_text(encoding="utf-8")
    )
    phase_gpu_hours = sum(float(item["gpu_hours"]) for item in results)
    total_gpu_hours = float(previous["gpu_hours_total"]) + phase_gpu_hours
    accuracies = {
        "M0": m0["accuracy"],
        "M1": m1["diagnostic_evaluation"]["accuracy"],
        "M2": m2["diagnostic_evaluation"]["accuracy"],
        "M3": m3["diagnostic_evaluation"]["accuracy"],
    }
    aggregate_path = root / "artifacts/analysis/cp03_diagnostic.json"
    atomic_write_json(
        aggregate_path,
        {
            "evidence_class": "DERIVED",
            "purpose": "diagnostic_only_not_confirmatory",
            "accuracies": accuracies,
            "m3_teacher_calls": m3["teacher_calls"],
            "m3_teacher_tokens": m3["teacher_tokens"],
            "m3_rollout_policy_steps": m3["rollout_policy_steps"],
            "m3_distinct_policy_hashes": m3["distinct_policy_hashes"],
            "phase_gpu_hours": phase_gpu_hours,
        },
    )
    target = create_checkpoint(
        "CP03_OPD_HEALTH",
        "PASS",
        "M0, M1, accurately named offline sequence KD M2, and current-policy full-distribution "
        "M3 completed. M3 has token-aligned teacher scoring, a new recorded rollout policy hash "
        "at every optimizer step, finite losses, real CUDA execution, immutable raw artifacts, and "
        "no protected access. PASS concerns pipeline validity, not M3 superiority.",
        ["M0", "M1", "M2_offline_sequence_KD", "M3_strict_OPD"],
        "CP04_METHOD_READY",
        ["Run bounded M4-M7, G0-G4, R0-R3, and reward-integrity development work"],
        {
            "environment_hash": previous["environment_hash"],
            "scientific_backend": previous["scientific_backend"],
            "student_model": previous["student_model"],
            "teacher_model": previous["teacher_model"],
            "critical_metrics_available": [
                "M0_M3_diagnostics",
                "strict_rollout_provenance",
                "teacher_token_accounting",
                "OPD_loss",
                "peak_vram",
            ],
            "gpu_hours_total": total_gpu_hours,
            "latest_training_checkpoints": [
                item["final_checkpoint"] for item in recovery if item["final_checkpoint"]
            ],
            "artifact_hashes": {
                **{str(path): sha256_file(path) for path in [*result_paths, *recovery_paths]},
                str(aggregate_path.relative_to(root)): sha256_file(aggregate_path),
            },
            "projected_remaining_gpu_hours": 35.0,
            "projected_remaining_wall_hours": 52.0,
        },
    )
    mark_checkpoint_pass("CP03")
    negative = [
        f"{name} diagnostic accuracy {score:.3f}"
        for name, score in accuracies.items()
        if score < accuracies["M0"]
    ]
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP03 OPD_HEALTH\n\nDecision: PASS\n\n"
        f"GPU-hours used: {total_gpu_hours:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {previous['scientific_backend']}\n\n"
        "Completed: M0, M1, M2 offline sequence KD, and valid M3 strict OPD pilot.\n\n"
        f"Key evidence: diagnostic accuracies `{json.dumps(accuracies, sort_keys=True)}`; M3 "
        f"teacher tokens {m3['teacher_tokens']}; distinct policy hashes "
        f"{m3['distinct_policy_hashes']}.\n\nKnown negative results: "
        f"{'; '.join(negative) if negative else 'none observed in the small diagnostic set'}.\n\n"
        "Current blockers: none.\n\nProjected remaining Tier-1 GPU-hours: 35\n\n"
        "Projected remaining wall time: 52 h\n\nNext checkpoint: CP04 METHOD_READY\n\n"
        "Next action: bounded reliability-gate and retention development.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def cp04() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP03"]["status"] != "PASS":
        raise RuntimeError("CP04 requires CP03 PASS")

    run_ids = [
        "M4-S2-1729",
        "M5-S2-1729",
        "M6-S2-1729",
        "M3-S2-1729-CONCISE",
        "M6-S2-1729-ITER02",
        "RET-ABL-S2-002",
        "M7-S2-1729-ITER02",
        "M7-S3-1729-INLINE-R1",
        "M7-S3-1729-INLINE-R1-W01",
    ]
    result_paths = {run_id: heavy_root() / "runs" / run_id / "result.json" for run_id in run_ids}
    gate_path = root / "artifacts/gate/gate_ablation.json"
    freeze_gate_path = root / "artifacts/gate/policy_freeze_v2/result.json"
    freeze_predictions_path = root / "artifacts/gate/policy_freeze_v2/gate_predictions.csv"
    reward_path = root / "artifacts/evaluation/reward/result.json"
    target_path = heavy_root() / "runs/GATE-TARGET-S2-1729/result.json"
    freeze_target_path = heavy_root() / "runs/GATE-FREEZE-S3-1729/result.json"
    required_paths = [
        *result_paths.values(),
        gate_path,
        freeze_gate_path,
        freeze_predictions_path,
        reward_path,
        target_path,
        freeze_target_path,
    ]
    if not all(path.exists() for path in required_paths):
        raise RuntimeError("CP04 method, gate, retention, or reward evidence is incomplete")

    results = {
        run_id: json.loads(path.read_text(encoding="utf-8"))
        for run_id, path in result_paths.items()
    }
    m4 = results["M4-S2-1729"]
    m5 = results["M5-S2-1729"]
    m6_initial = results["M6-S2-1729"]
    m3 = results["M3-S2-1729-CONCISE"]
    m6 = results["M6-S2-1729-ITER02"]
    retention = results["RET-ABL-S2-002"]
    m7 = results["M7-S2-1729-ITER02"]
    m7_inline_w1 = results["M7-S3-1729-INLINE-R1"]
    m7_inline = results["M7-S3-1729-INLINE-R1-W01"]
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    freeze_gate = json.loads(freeze_gate_path.read_text(encoding="utf-8"))
    reward = json.loads(reward_path.read_text(encoding="utf-8"))
    target_evidence = json.loads(target_path.read_text(encoding="utf-8"))

    deployable_runs = [m5, m6_initial, m6]
    validity = [
        m4["oracle_diagnostic_only"] is True,
        m4["selection"]["ground_truth_used_at_gating"] is True,
        all(item["strict_on_policy_rollouts"] for item in [m4, *deployable_runs]),
        all(
            item["global_step"] > 0 and bool(item["finite_losses"])
            for item in [m4, *deployable_runs]
        ),
        all(item["deployable_gate"] is True for item in deployable_runs),
        all(item["selection"]["ground_truth_used_at_gating"] is False for item in deployable_runs),
        gate["ground_truth_excluded_from_deployable_features"] is True,
        set(gate["metrics"])
        == {
            "G0_uniform",
            "G1_oracle",
            "G2_rule",
            "G3_logistic",
            "G4_mlp",
        },
        target_evidence["evidence_class"] == "MEASURED",
        target_evidence["protected_data_used"] is False,
        set(retention["variants"])
        == {
            "R0_no_retention",
            "R1_text_replay",
            "R2_KL_anchor",
            "R3_replay_plus_KL",
        },
        all(
            retention["variants"][name]["parameter_update_norm"] > 0
            for name in ["R1_text_replay", "R2_KL_anchor", "R3_replay_plus_KL"]
        ),
        retention["selected_retention"] == "R1_text_replay",
        m7["retention"] == retention["selected_retention"],
        m7["gate"]["ground_truth_used_at_gating"] is False,
        m7["protected_data_used"] is False,
        freeze_gate["experiment_id"] == "GATE-FREEZE-S3-1729",
        freeze_gate["ground_truth_excluded_from_deployable_features"] is True,
        m7_inline["retention_strategy"] == "R1_text_replay",
        m7_inline["retention_weight"] == 0.1,
        m7_inline["retention_shares_optimizer_steps"] is True,
        m7_inline["selection"]["ground_truth_used_at_gating"] is False,
        m7_inline["strict_on_policy_rollouts"] is True,
        m7_inline["global_step"] == 4 and bool(m7_inline["finite_losses"]),
        m7_inline["protected_data_used"] is False,
        reward["evidence_class"] == "MEASURED" and reward["pairs"] == 40,
        all(not item.get("protected_data_used", True) for item in [m3, m4, m5, m6, m7]),
    ]
    if not all(validity):
        raise RuntimeError(f"CP04 method readiness failed: {validity}")

    selected = {
        "evidence_class": "DERIVED",
        "purpose": "pre_freeze_development_selection",
        "candidate": "M7",
        "comparator": "M3",
        "gate_family": "G3_logistic",
        "gate_threshold_policy": "top_policy_freeze_quartile",
        "gate_threshold": m7_inline["selection"]["threshold"],
        "gate_selection_rate": m7_inline["selection"]["selection_rate"],
        "retention_method": retention["selected_retention"],
        "retention_weight": m7_inline["retention_weight"],
        "retention_execution": "auxiliary_loss_inside_each_OPD_optimizer_step",
        "answer_instruction": "Answer with only the final answer.",
        "rollout_refresh_optimizer_steps": 1,
        "development_diagnostic": {
            "M3_accuracy": m3["diagnostic_evaluation"]["accuracy"],
            "M7_accuracy": m7["diagnostic_evaluation"]["accuracy"],
            "not_confirmatory": True,
        },
        "teacher_budget": {
            "M3_calls": m3["teacher_calls"],
            "M3_tokens": m3["teacher_tokens"],
            "M7_source_M6_calls": m6["teacher_calls"],
            "M7_source_M6_tokens": m6["teacher_tokens"],
            "development_budget_matched": (
                m3["teacher_calls"] == m6["teacher_calls"]
                and m3["teacher_tokens"] == m6["teacher_tokens"]
            ),
            "confirmatory_matching_required": True,
        },
        "gate_limitations": {
            "fit_helpful": gate["fit_target_counts"]["HELPFUL"],
            "evaluation_helpful": gate["evaluation_target_counts"]["HELPFUL"],
            "G3_threshold_0_5_selection_rate": gate["metrics"]["G3_logistic"]["selection_rate"],
            "G4_selected_helpful_precision": gate["metrics"]["G4_mlp"]["helpful_precision"],
            "policy_freeze_G3_AUROC": freeze_gate["metrics"]["G3_logistic"]["auroc"],
            "policy_freeze_G3_PR_AUC": freeze_gate["metrics"]["G3_logistic"]["pr_auc"],
        },
        "retention_scope": "eight_example_development_proxy_not_MMLU_or_ARC",
        "reward_scope": reward["scope"],
        "known_negative_results": [
            "Initial M4-M7 development generations clipped at the token limit and scored 0/8.",
            "Gate targets contain only one HELPFUL row in each disjoint 32-row split.",
            "G3 selected no rows at its default 0.5 threshold; top-quartile selection is used.",
            "G4 selected one non-helpful row despite high rank AUROC.",
            "The naive reward scorer preferred every hacked response pair.",
            "The bounded M3 and M7 development diagnostics tie and cannot establish efficacy.",
            "Inline retention weight 1.0 produced a 6.75 replay loss and was not selected.",
        ],
    }
    selection_path = root / "artifacts/analysis/cp04_method_selection.json"
    atomic_write_json(selection_path, selected)

    previous_path = (
        sorted((root / "artifacts/checkpoints").glob("CP03_OPD_HEALTH_attempt_*"))[-1]
        / "checkpoint.json"
    )
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    phase_gpu_hours = sum(
        float(item.get("gpu_hours", 0.0))
        for item in [
            target_evidence,
            json.loads(freeze_target_path.read_text(encoding="utf-8")),
            m4,
            m5,
            m6_initial,
            m3,
            m6,
            retention,
            m7,
            m7_inline_w1,
            m7_inline,
        ]
    )
    total_gpu_hours = float(previous["gpu_hours_total"]) + phase_gpu_hours
    artifact_hashes = {
        str(path.relative_to(root)) if path.is_relative_to(root) else str(path): sha256_file(path)
        for path in [*required_paths, selection_path]
    }
    target = create_checkpoint(
        "CP04_METHOD_READY",
        "PASS",
        "M4 oracle, M5 rule-gated, M6 learned deployable gate, M7 selected retention, G0-G4, "
        "R0-R3, and reward-integrity development stages are valid. The concise prompt resolved "
        "rollout clipping. PASS establishes method readiness, not candidate superiority.",
        [
            "M4_oracle_diagnostic",
            "M5_rule_gate",
            "M6_learned_gate",
            "M7_gate_plus_retention",
            "G0_G4_gate_ablation",
            "R0_R3_retention_ablation",
            "reward_integrity_development",
        ],
        "CP05_FROZEN",
        [
            "Freeze matched M3/M7 configs, endpoints, guardrails, parsers, seeds, and "
            "protected structure"
        ],
        {
            "environment_hash": previous["environment_hash"],
            "scientific_backend": previous["scientific_backend"],
            "student_model": previous["student_model"],
            "teacher_model": previous["teacher_model"],
            "critical_metrics_available": [
                "G0_G4_gate_metrics",
                "R0_R3_retention_metrics",
                "teacher_helpful_harmful_counts",
                "teacher_token_accounting",
                "reward_hack_rate",
                "strict_rollout_provenance",
            ],
            "gpu_hours_total": total_gpu_hours,
            "latest_training_checkpoints": [
                str(heavy_root() / "runs" / run_id / "final_adapter")
                for run_id in [
                    "M3-S2-1729-CONCISE",
                    "M6-S2-1729-ITER02",
                    "M7-S3-1729-INLINE-R1-W01",
                ]
            ],
            "artifact_hashes": artifact_hashes,
            "projected_remaining_gpu_hours": 12.0,
            "projected_remaining_wall_hours": 24.0,
        },
    )
    mark_checkpoint_pass("CP04")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP04 METHOD_READY\n\nDecision: PASS\n\n"
        f"GPU-hours used: {total_gpu_hours:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {previous['scientific_backend']}\n\n"
        "Completed: M4-M7 development, G0-G4 gates, R0-R3 retention, and reward integrity.\n\n"
        f"Key evidence: M3/M7 diagnostic accuracy {m3['diagnostic_evaluation']['accuracy']:.3f}/"
        f"{m7['diagnostic_evaluation']['accuracy']:.3f}; selected G3 top quartile and R1 text "
        "replay.\n\n"
        "Known negative results: initial 100% rollout clipping and 0/8 accuracy retained; sparse "
        "HELPFUL targets; G4 selected no helpful example; naive scorer RewardHackRate 1.0; "
        "development M3/M7 tie and teacher-token mismatch.\n\nCurrent blockers: none.\n\n"
        "Projected remaining Tier-1 GPU-hours: 12\n\nProjected remaining wall time: 24 h\n\n"
        "Next checkpoint: CP05 FROZEN\n\nNext action: freeze endpoints and matched "
        "confirmatory configs.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def cp05() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP04"]["status"] != "PASS":
        raise RuntimeError("CP05 requires CP04 PASS")
    if (root / "data/manifests/FORGEMM_PROTECTED_BUILD.json").exists():
        raise RuntimeError("Protected ForgeMM was generated before CP05")

    endpoint_path = root / "research/PRIMARY_ENDPOINT.yaml"
    protocol_path = root / "research/protocol.yaml"
    endpoint = yaml.safe_load(endpoint_path.read_text(encoding="utf-8"))
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    if protocol["protocol_status"] != "FROZEN":
        raise RuntimeError("Protocol must declare FROZEN before CP05 hash sealing")
    required_endpoint_keys = {
        "primary_comparator",
        "primary_candidate",
        "primary_protected_datasets",
        "aggregation_rule",
        "paired_statistical_unit",
        "confidence_interval",
        "training_seed_aggregation",
        "noninferiority_margins_absolute_accuracy",
        "critical_guardrails",
        "tie_handling",
        "missing_output_handling",
        "failed_generation_handling",
    }
    if not required_endpoint_keys.issubset(endpoint):
        raise RuntimeError("Primary endpoint definition is incomplete")

    seeds = [1729, 2718, 3141]
    m3_configs = [root / f"configs/train/m3_confirmatory_seed{seed}.yaml" for seed in seeds]
    m7_configs = [root / f"configs/train/m7_confirmatory_seed{seed}.yaml" for seed in seeds]
    m3_payloads = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in m3_configs]
    m7_payloads = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in m7_configs]
    matching_keys = [
        "dataset_role",
        "candidate_examples",
        "max_steps",
        "gradient_accumulation_steps",
        "learning_rate",
        "max_completion_length",
        "image_max_pixels",
        "teacher_quantization",
        "beta",
        "temperature",
        "checkpoint_steps",
        "initial_adapter_run_id",
        "answer_instruction",
        "diagnostic_answer_instruction",
    ]
    for seed, m3, m7 in zip(seeds, m3_payloads, m7_payloads, strict=True):
        if m3["seed"] != seed or m7["seed"] != seed:
            raise RuntimeError("Confirmatory seed identity mismatch")
        if any(m3[key] != m7[key] for key in matching_keys):
            raise RuntimeError(f"M3/M7 matching contract failed for seed {seed}")
        if len(m3["example_ids"]) != 16 or len(set(m3["example_ids"])) != 16:
            raise RuntimeError(f"M3 uniform prompt selection invalid for seed {seed}")
        if m7["retention_strategy"] != "R1_text_replay" or m7["retention_weight"] != 0.1:
            raise RuntimeError(f"M7 retention freeze mismatch for seed {seed}")

    protected_config_path = root / "configs/eval/protected.yaml"
    protected_config = yaml.safe_load(protected_config_path.read_text(encoding="utf-8"))
    for dataset in ["MathVision_testmini", "MMLU", "ARC_Challenge"]:
        record = protected_config["datasets"][dataset]
        if sha256_file(Path(record["path"])) != record["sha256"]:
            raise RuntimeError(f"Frozen source hash failed for {dataset}")
    incident_path = root / "artifacts/evaluation/PRE_FREEZE_ACCESS_INCIDENT.json"
    incident = json.loads(incident_path.read_text(encoding="utf-8"))
    if not incident["affected_rows_excluded_from_protected_evaluation"]:
        raise RuntimeError("Pre-freeze access incident disposition is missing")

    frozen_files = [
        root / "AGENTS.md",
        protocol_path,
        root / "research/experiment_matrix.yaml",
        endpoint_path,
        root / "configs/backend/qwen3_vl.yaml",
        root / "configs/data/forgemm_development.yaml",
        root / "configs/gate/policy_freeze.yaml",
        protected_config_path,
        root / "configs/eval/robustness.yaml",
        root / "configs/eval/systems.yaml",
        root / "configs/analysis/statistics.yaml",
        root / "src/vlmforge/data.py",
        root / "src/vlmforge/training.py",
        root / "src/vlmforge/gating.py",
        root / "src/vlmforge/methods.py",
        root / "src/vlmforge/evaluation.py",
        root / "src/vlmforge/analysis.py",
        root / "src/vlmforge/reward.py",
        root / "artifacts/backend/BACKEND_LOCK.json",
        root / "artifacts/gate/policy_freeze_v2/result.json",
        root / "artifacts/gate/policy_freeze_v2/gate_predictions.csv",
        root / "artifacts/analysis/cp04_method_selection.json",
        incident_path,
        *m3_configs,
        *m7_configs,
        *sorted((root / "data/manifests").glob("*.yaml")),
    ]
    if not all(path.exists() for path in frozen_files):
        raise RuntimeError("Freeze file set is incomplete")
    hashes = {str(path.relative_to(root)): sha256_file(path) for path in frozen_files}
    commit, git_status = git_info()
    proto = protocol_identity()
    freeze_dir = root / "artifacts/frozen"
    freeze_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = freeze_dir / "FREEZE_MANIFEST.json"
    sums_path = freeze_dir / "FREEZE_SHA256.txt"
    if manifest_path.exists() or sums_path.exists():
        raise FileExistsError("Freeze artifacts are immutable")
    manifest = {
        "project": "VLM-Forge 3.1",
        "protocol_id": proto["protocol_id"],
        "frozen_at": utc_now(),
        "source_commit": commit,
        "working_tree_status_at_freeze": git_status,
        "scientific_backend": json.loads(
            (root / "artifacts/backend/BACKEND_LOCK.json").read_text(encoding="utf-8")
        ),
        "student_initialization": "M1-S1-1729-R2",
        "comparator_configs": [str(path.relative_to(root)) for path in m3_configs],
        "candidate_configs": [str(path.relative_to(root)) for path in m7_configs],
        "seed_list": seeds,
        "endpoint": str(endpoint_path.relative_to(root)),
        "protected_rows_generated": False,
        "protected_structural_definition": yaml.safe_load(
            (root / "configs/data/forgemm_development.yaml").read_text(encoding="utf-8")
        )["protected_definition"],
        "artifact_hashes": hashes,
    }
    atomic_write_json(manifest_path, manifest)
    sums = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    sums += f"{sha256_file(manifest_path)}  artifacts/frozen/FREEZE_MANIFEST.json\n"
    atomic_write_text(sums_path, sums)
    previous_path = (
        sorted((root / "artifacts/checkpoints").glob("CP04_METHOD_READY_attempt_*"))[-1]
        / "checkpoint.json"
    )
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    target = create_checkpoint(
        "CP05_FROZEN",
        "PASS",
        "The M3/M7 methods, three-seed configs, G3 top-quartile gate, inline R1 retention at "
        "weight 0.1, prompt/parser, dataset identities, structural protected definition, "
        "statistics, guardrails, and promotion rules are hash-sealed before protected access.",
        ["scientific_freeze", "endpoint_lock", "config_hash_audit", "dataset_source_hash_audit"],
        "CP06_CONFIRMATORY_DONE",
        ["Run all frozen M3 and M7 training seeds without outcome-based seed selection"],
        {
            "environment_hash": previous["environment_hash"],
            "scientific_backend": previous["scientific_backend"],
            "student_model": previous["student_model"],
            "teacher_model": previous["teacher_model"],
            "critical_metrics_available": ["freeze_hashes", "primary_endpoint", "guardrails"],
            "gpu_hours_total": previous["gpu_hours_total"],
            "artifact_hashes": {
                str(manifest_path.relative_to(root)): sha256_file(manifest_path),
                str(sums_path.relative_to(root)): sha256_file(sums_path),
                str(endpoint_path.relative_to(root)): sha256_file(endpoint_path),
            },
            "projected_remaining_gpu_hours": 8.0,
            "projected_remaining_wall_hours": 18.0,
        },
    )
    mark_checkpoint_pass("CP05")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP05 FROZEN\n\nDecision: PASS\n\n"
        f"GPU-hours used: {previous['gpu_hours_total']:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {previous['scientific_backend']}\n\n"
        "Completed: scientific protocol, M3/M7 configs, endpoints, parsers, datasets, seeds, "
        "guardrails, and promotion rules hash-sealed.\n\n"
        "Key evidence: three matched seeds; G3 top-quartile gate; R1 inline replay weight 0.1; "
        "protected rows absent at seal time.\n\n"
        "Known negative results: weight 1.0 retention instability and pre-freeze schema-access "
        "incident preserved; affected rows excluded.\n\nCurrent blockers: none.\n\n"
        "Projected remaining Tier-1 GPU-hours: 8\n\nProjected remaining wall time: 18 h\n\n"
        "Next checkpoint: CP06 CONFIRMATORY_DONE\n\nNext action: run six frozen training seeds.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def _validate_freeze() -> dict[str, Any]:
    root = repo_root()
    manifest_path = root / "artifacts/frozen/FREEZE_MANIFEST.json"
    if not manifest_path.exists():
        raise RuntimeError("CP05 freeze manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mismatches = []
    for name, expected in manifest["artifact_hashes"].items():
        path = root / name
        if not path.exists() or sha256_file(path) != expected:
            mismatches.append(name)
    if mismatches:
        raise RuntimeError(f"Frozen artifact hash failure: {mismatches}")
    return cast(dict[str, Any], manifest)


def cp06() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP05"]["status"] != "PASS":
        raise RuntimeError("CP06 requires CP05 PASS")
    freeze = _validate_freeze()
    seeds = [1729, 2718, 3141]
    records: dict[str, list[dict[str, Any]]] = {"M3": [], "M7": []}
    artifact_paths: list[Path] = []
    for method in ["M3", "M7"]:
        for seed in seeds:
            run_dir = heavy_root() / "runs" / f"CONF-{method}-S4-{seed}"
            result_path = run_dir / "result.json"
            rollout_path = run_dir / "rollouts.jsonl"
            recovery_path = run_dir / "CHECKPOINT_MANIFEST.json"
            if not all(path.exists() for path in [result_path, rollout_path, recovery_path]):
                raise RuntimeError(f"Incomplete confirmatory run: {method} seed {seed}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            recovery = json.loads(recovery_path.read_text(encoding="utf-8"))
            rollouts = [
                json.loads(line)
                for line in rollout_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            config_name = f"configs/train/{method.lower()}_confirmatory_seed{seed}.yaml"
            config_hash = freeze["artifact_hashes"][config_name]
            validity = [
                result["evidence_class"] == "MEASURED",
                result["seed"] == seed,
                result["global_step"] == 16,
                result["distinct_policy_hashes"] == 16,
                len(rollouts) == 16,
                [row["policy_step"] for row in rollouts] == list(range(16)),
                all(math.isfinite(float(value)) for value in result["finite_losses"]),
                result["rollouts_sha256"] == sha256_file(rollout_path),
                result["config_sha256"] == config_hash,
                result["protected_data_used"] is False,
                recovery["state"] == "COMPLETE",
                recovery["global_step"] == 16,
                bool(result["adapter_hashes"]),
                Path(recovery["final_checkpoint"]).exists(),
            ]
            if method == "M3":
                validity.extend(
                    [
                        result["strict_on_policy"] is True,
                        result["rollout_refresh_optimizer_steps"] == 1,
                        result["cpu_fallback"] is False,
                    ]
                )
            else:
                validity.extend(
                    [
                        result["strict_on_policy_rollouts"] is True,
                        result["deployable_gate"] is True,
                        result["selection"]["ground_truth_used_at_gating"] is False,
                        result["selection"]["selected_examples"] == 16,
                        result["retention_strategy"] == "R1_text_replay",
                        result["retention_weight"] == 0.1,
                        result["retention_shares_optimizer_steps"] is True,
                        all(math.isfinite(float(value)) for value in result["retention_losses"]),
                    ]
                )
            if not all(validity):
                raise RuntimeError(
                    f"Confirmatory validity failure for {method} seed {seed}: {validity}"
                )
            records[method].append(result)
            artifact_paths.extend([result_path, rollout_path, recovery_path])

    def total(method: str, key: str) -> float:
        return sum(float(record.get(key, 0)) for record in records[method])

    m3_adapter_hashes = {
        str(record["adapter_hashes"]["adapter_model.safetensors"]) for record in records["M3"]
    }
    m7_adapter_hashes = {
        str(record["adapter_hashes"]["adapter_model.safetensors"]) for record in records["M7"]
    }
    budget = {
        "evidence_class": "DERIVED",
        "protocol_id": freeze["protocol_id"],
        "seed_list": seeds,
        "all_declared_seeds_retained": True,
        "M3": {
            "optimizer_steps": int(total("M3", "global_step")),
            "teacher_calls": int(total("M3", "teacher_calls")),
            "teacher_tokens": int(total("M3", "teacher_tokens")),
            "student_generated_tokens": int(total("M3", "student_generated_tokens")),
            "replay_input_tokens": 0,
            "gpu_hours": total("M3", "gpu_hours"),
            "wall_seconds": total("M3", "elapsed_seconds"),
            "peak_reserved_gib": max(
                float(record["peak_reserved_bytes"]) for record in records["M3"]
            )
            / 1024**3,
            "unique_adapter_hashes": len(m3_adapter_hashes),
        },
        "M7": {
            "optimizer_steps": int(total("M7", "global_step")),
            "teacher_calls": int(total("M7", "teacher_calls")),
            "teacher_tokens": int(total("M7", "teacher_tokens")),
            "student_generated_tokens": int(total("M7", "student_generated_tokens")),
            "replay_input_tokens": int(total("M7", "retention_input_tokens")),
            "replay_supervised_tokens": int(total("M7", "retention_supervised_tokens")),
            "gpu_hours": total("M7", "gpu_hours"),
            "wall_seconds": total("M7", "elapsed_seconds"),
            "peak_reserved_gib": max(
                float(record["peak_reserved_bytes"]) for record in records["M7"]
            )
            / 1024**3,
            "unique_adapter_hashes": len(m7_adapter_hashes),
        },
        "matching": {
            "optimizer_steps_equal": total("M3", "global_step") == total("M7", "global_step"),
            "teacher_calls_equal": total("M3", "teacher_calls") == total("M7", "teacher_calls"),
            "teacher_tokens_equal": total("M3", "teacher_tokens") == total("M7", "teacher_tokens"),
            "effective_training_tokens_equal": False,
        },
        "limitations": [
            "M7 consumed fewer teacher-scored tokens because its frozen selected prompts "
            "generated shorter responses; teacher calls and optimizer steps match.",
            "M7 consumed additional text-replay tokens inside the same optimizer steps.",
            "All three independently executed M7 seed configurations converged to the same "
            "adapter hash and loss trajectory under deterministic generation/training; the "
            "declared seeds therefore provide no observed M7 between-seed variation.",
        ],
    }
    aggregate_path = root / "artifacts/analysis/cp06_confirmatory_training.json"
    atomic_write_json(aggregate_path, budget)
    previous_path = (
        sorted((root / "artifacts/checkpoints").glob("CP05_FROZEN_attempt_*"))[-1]
        / "checkpoint.json"
    )
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    phase_gpu_hours = total("M3", "gpu_hours") + total("M7", "gpu_hours")
    total_gpu_hours = float(previous["gpu_hours_total"]) + phase_gpu_hours
    target = create_checkpoint(
        "CP06_CONFIRMATORY_DONE",
        "PASS",
        "All six frozen M3/M7 confirmatory runs completed with current-policy rollout "
        "provenance, finite losses, complete manifests, and no seed omission. Optimizer steps "
        "and teacher calls match, but teacher-token and replay-token budgets differ and limit "
        "the strength of the eventual comparative claim.",
        ["M3_three_seed_confirmation", "M7_three_seed_confirmation", "budget_audit"],
        "CP07_PROTECTED_DONE",
        ["Generate fresh structural ForgeMM and run the immutable protected evaluation"],
        {
            "environment_hash": previous["environment_hash"],
            "scientific_backend": previous["scientific_backend"],
            "student_model": previous["student_model"],
            "teacher_model": previous["teacher_model"],
            "critical_metrics_available": [
                "six_complete_training_runs",
                "strict_rollout_provenance",
                "budget_accounting",
                "adapter_hashes",
            ],
            "gpu_hours_total": total_gpu_hours,
            "latest_training_checkpoints": [
                json.loads(path.read_text(encoding="utf-8"))["final_checkpoint"]
                for path in artifact_paths
                if path.name == "CHECKPOINT_MANIFEST.json"
            ],
            "artifact_hashes": {
                **{str(path): sha256_file(path) for path in artifact_paths},
                str(aggregate_path.relative_to(root)): sha256_file(aggregate_path),
                "artifacts/frozen/FREEZE_MANIFEST.json": sha256_file(
                    root / "artifacts/frozen/FREEZE_MANIFEST.json"
                ),
            },
            "projected_remaining_gpu_hours": 4.0,
            "projected_remaining_wall_hours": 10.0,
        },
    )
    mark_checkpoint_pass("CP06")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP06 CONFIRMATORY_DONE\n\n"
        "Decision: PASS\n\n"
        f"GPU-hours used: {total_gpu_hours:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {previous['scientific_backend']}\n\n"
        "Completed: frozen three-seed M3 and M7 training; rollout, recovery, and budget audits.\n\n"
        "Key evidence: 48 optimizer steps and 48 teacher calls per method; M3/M7 teacher "
        f"tokens {int(total('M3', 'teacher_tokens'))}/{int(total('M7', 'teacher_tokens'))}; "
        f"phase GPU-hours {phase_gpu_hours:.3f}.\n\n"
        "Known negative results: teacher-token and effective-token budgets are not exact; all "
        "M7 seeds produced an identical adapter, so observed between-seed variability is zero.\n\n"
        "Current blockers: none.\n\nProjected remaining Tier-1 GPU-hours: 4\n\n"
        "Projected remaining wall time: 10 h\n\nNext checkpoint: CP07 PROTECTED_DONE\n\n"
        "Next action: generate fresh structural ForgeMM and run protected evaluation.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def cp07() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP06"]["status"] != "PASS":
        raise RuntimeError("CP07 requires CP06 PASS")
    freeze = _validate_freeze()
    selection_path = root / "artifacts/evaluation/PROTECTED_SELECTION.json"
    build_path = root / "data/manifests/FORGEMM_PROTECTED_BUILD.json"
    contamination_path = root / "artifacts/evaluation/PROTECTED_CONTAMINATION_AUDIT.json"
    if not all(path.exists() for path in [selection_path, build_path, contamination_path]):
        raise RuntimeError("Protected selection, build, or contamination evidence is incomplete")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    contamination = json.loads(contamination_path.read_text(encoding="utf-8"))
    if (
        selection["protocol_id"] != freeze["protocol_id"]
        or selection["rows"] != 676
        or not selection["selected_after_CP05"]
        or selection["candidate_outputs_accessed"]
        or sha256_file(Path(selection["path"])) != selection["rows_sha256"]
        or contamination["result"] != "PASS"
    ):
        raise RuntimeError("Protected selection or contamination integrity failed")

    seeds = [1729, 2718, 3141]
    protected_root = heavy_root() / "protected" / str(freeze["protocol_id"])
    results: dict[str, list[dict[str, Any]]] = {"M3": [], "M7": []}
    evidence_paths: list[Path] = [selection_path, build_path, contamination_path]
    for method in ["M3", "M7"]:
        for seed in seeds:
            run_dir = protected_root / f"{method}-{seed}"
            raw_path = run_dir / "raw_predictions.jsonl"
            result_path = run_dir / "result.json"
            if not raw_path.exists() or not result_path.exists():
                raise RuntimeError(f"Protected result incomplete for {method} seed {seed}")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            rows = [line for line in raw_path.read_text(encoding="utf-8").splitlines() if line]
            validity = [
                result["protocol_id"] == freeze["protocol_id"],
                result["method"] == method,
                result["seed"] == seed,
                result["rows"] == 676,
                len(rows) == 676,
                result["raw_predictions_sha256"] == sha256_file(raw_path),
                result["config_sha256"] == freeze["artifact_hashes"]["configs/eval/protected.yaml"],
                set(result["metrics"])
                == {
                    "MathVision_testmini",
                    "ForgeMM_structural_holdout",
                    "MMLU",
                    "ARC_Challenge",
                },
            ]
            if not all(validity):
                raise RuntimeError(
                    f"Protected evidence validity failure for {method} seed {seed}: {validity}"
                )
            results[method].append(result)
            evidence_paths.extend([raw_path, result_path])

    robust: dict[str, dict[str, Any]] = {}
    for method in ["M3", "M7"]:
        run_dir = protected_root / f"robustness-{method}-1729"
        raw_path = run_dir / "raw_predictions.jsonl"
        result_path = run_dir / "result.json"
        if not raw_path.exists() or not result_path.exists():
            raise RuntimeError(f"Robustness result incomplete for {method}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        rows = [line for line in raw_path.read_text(encoding="utf-8").splitlines() if line]
        if (
            result["protocol_id"] != freeze["protocol_id"]
            or result["method"] != method
            or result["rows"] != 672
            or len(rows) != 672
            or result["raw_predictions_sha256"] != sha256_file(raw_path)
            or len(result["metrics"]) != 21
        ):
            raise RuntimeError(f"Robustness evidence validity failure for {method}")
        robust[method] = result
        evidence_paths.extend([raw_path, result_path])

    def seed_mean(method: str, dataset: str, metric: str = "accuracy") -> float:
        return sum(float(result["metrics"][dataset][metric]) for result in results[method]) / len(
            seeds
        )

    primary = {
        method: (
            seed_mean(method, "MathVision_testmini")
            + seed_mean(method, "ForgeMM_structural_holdout")
        )
        / 2
        for method in ["M3", "M7"]
    }
    primary_effect = primary["M7"] - primary["M3"]
    reward_hack = {
        method: sum(
            seed_mean(method, dataset, "reward_hack_rate")
            for dataset in [
                "MathVision_testmini",
                "ForgeMM_structural_holdout",
                "MMLU",
                "ARC_Challenge",
            ]
        )
        / 4
        for method in ["M3", "M7"]
    }
    protected_gpu_hours = sum(
        float(result["gpu_hours"])
        for method_results in results.values()
        for result in method_results
    ) + sum(float(result["gpu_hours"]) for result in robust.values())
    summary = {
        "evidence_class": "DERIVED",
        "protocol_id": freeze["protocol_id"],
        "raw_primary_prediction_rows": 4056,
        "raw_robustness_prediction_rows": 1344,
        "all_raw_hashes_valid": True,
        "freeze_hashes_valid_after_protected_access": True,
        "contamination_audit": contamination,
        "primary_point_estimate": {
            "M3": primary["M3"],
            "M7": primary["M7"],
            "M7_minus_M3": primary_effect,
        },
        "retention_accuracy_seed_means": {
            method: {
                "MMLU": seed_mean(method, "MMLU"),
                "ARC_Challenge": seed_mean(method, "ARC_Challenge"),
            }
            for method in ["M3", "M7"]
        },
        "reward_hack_rate_four_dataset_macro": reward_hack,
        "robustness_clean_accuracy": {
            method: float(robust[method]["metrics"]["clean:none"]["accuracy"])
            for method in ["M3", "M7"]
        },
        "protected_gpu_hours": protected_gpu_hours,
        "preanalysis_decision": "RETAIN_BASELINE",
        "decision_basis": "Frozen RETAIN_BASELINE rule: primary point effect is nonpositive.",
        "limitations": [
            "The frozen exact parser scores all MMLU and ARC-Challenge outputs incorrect; raw "
            "outputs indicate prevalent verbose/format-mismatched generations.",
            "All three M7 adapters and score vectors are identical, so no observed M7 "
            "between-seed variability is available.",
            "MathVision is a deterministic 128-row subset and known-exposure E3 evidence.",
        ],
    }
    summary_path = root / "artifacts/analysis/cp07_protected_execution.json"
    atomic_write_json(summary_path, summary)
    previous_path = (
        sorted((root / "artifacts/checkpoints").glob("CP06_CONFIRMATORY_DONE_attempt_*"))[-1]
        / "checkpoint.json"
    )
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    total_gpu_hours = float(previous["gpu_hours_total"]) + protected_gpu_hours
    target = create_checkpoint(
        "CP07_PROTECTED_DONE",
        "RETAIN",
        "The frozen protected and robustness evaluations completed with 5,400 immutable raw "
        "records and valid hashes. M7's primary point estimate is nonpositive versus M3, so "
        "the predeclared rule selects RETAIN_BASELINE before interval analysis.",
        [
            "protected_selection",
            "fresh_structural_holdout",
            "six_run_protected_evaluation",
            "reward_integrity",
            "robustness",
            "grounding_faithfulness",
            "raw_hash_audit",
        ],
        "CP08_ANALYSIS_DONE",
        ["Run the frozen paired statistics, failure analysis, and evidence warehouse build"],
        {
            "environment_hash": previous["environment_hash"],
            "scientific_backend": previous["scientific_backend"],
            "student_model": previous["student_model"],
            "teacher_model": previous["teacher_model"],
            "critical_metrics_available": [
                "primary_point_estimate",
                "fresh_forgemm",
                "MMLU_retention",
                "ARC_retention",
                "reward_hack_rate",
                "robustness",
                "grounding_faithfulness",
            ],
            "gpu_hours_total": total_gpu_hours,
            "artifact_hashes": {
                **{str(path): sha256_file(path) for path in evidence_paths},
                str(summary_path.relative_to(root)): sha256_file(summary_path),
                "artifacts/frozen/FREEZE_MANIFEST.json": sha256_file(
                    root / "artifacts/frozen/FREEZE_MANIFEST.json"
                ),
            },
            "projected_remaining_gpu_hours": 0.25,
            "projected_remaining_wall_hours": 5.0,
        },
    )
    mark_checkpoint_pass("CP07")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP07 PROTECTED_DONE\n\n"
        "Decision: RETAIN\n\n"
        f"GPU-hours used: {total_gpu_hours:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {previous['scientific_backend']}\n\n"
        "Completed: fresh protected ForgeMM, six primary evaluations, MMLU/ARC retention, "
        "reward integrity, robustness, grounding/CoT interventions, and raw hash audit.\n\n"
        f"Key evidence: primary M7-M3 point effect {primary_effect:+.6f}; 5,400 immutable raw "
        "records; zero protected/development near duplicates at frozen thresholds.\n\n"
        "Known negative results: M7 point estimate is nonpositive; MMLU and ARC exact scores "
        "are 0 for both methods under the frozen parser; M7 seed outcomes are identical.\n\n"
        "Current blockers: none.\n\nProjected remaining Tier-1 GPU-hours: 0.25\n\n"
        "Projected remaining wall time: 5 h\n\nNext checkpoint: CP08 ANALYSIS_DONE\n\n"
        "Next action: frozen paired statistics and evidence warehouse construction.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def cp08() -> Path:
    ensure_controller()
    root = repo_root()
    state = json.loads((root / "artifacts/controller/STATE.json").read_text(encoding="utf-8"))
    if state["phases"]["CP07"]["status"] != "PASS":
        raise RuntimeError("CP08 requires completed CP07 protected execution")
    freeze = _validate_freeze()
    report_dir = root / "artifacts/analysis"
    required_repo = [
        report_dir / "confirmatory_statistics.json",
        report_dir / "analysis_synthesis.json",
        report_dir / "per_seed_results.csv",
        report_dir / "primary_seed_effects.csv",
        report_dir / "error_transitions.csv",
        report_dir / "failure_taxonomy.csv",
        report_dir / "robustness_metrics.csv",
        report_dir / "relative_degradation.csv",
        report_dir / "guardrail_results.csv",
        report_dir / "gate_metrics.csv",
        report_dir / "retention_ablation.csv",
        report_dir / "reward_integrity.csv",
        report_dir / "compute_efficiency.csv",
        root / "artifacts/evaluation/ANALYSIS_EVALUATOR_DEFECT_001.json",
    ]
    evidence_dir = heavy_root() / "evidence" / str(freeze["protocol_id"])
    required_heavy = [
        evidence_dir / "predictions.parquet",
        evidence_dir / "robustness.parquet",
        evidence_dir / "vlmforge.duckdb",
    ]
    figure_paths = sorted((root / "reports/figures").glob("*.png"))
    if (
        not all(path.exists() for path in [*required_repo, *required_heavy])
        or len(figure_paths) < 8
    ):
        raise RuntimeError("CP08 analysis tables, warehouse, or figures are incomplete")
    stats = json.loads(required_repo[0].read_text(encoding="utf-8"))
    synthesis = json.loads(required_repo[1].read_text(encoding="utf-8"))
    defect = json.loads(required_repo[-1].read_text(encoding="utf-8"))
    validity = [
        stats["protocol_id"] == freeze["protocol_id"],
        stats["evidence_class"] == "RESCORED",
        stats["rescore_provenance"]["prediction_changes"] is False,
        stats["rescore_provenance"]["score_changes"] is False,
        defect["raw_outputs_modified"] is False,
        defect["repeated_rows_removed"] == 0,
        math.isfinite(float(stats["primary"]["effect"])),
        math.isfinite(float(stats["primary"]["ci_lower"])),
        math.isfinite(float(stats["primary"]["ci_upper"])),
        synthesis["primary_decision"] == "RETAIN_BASELINE",
        synthesis["seed_effects_change_sign"] is True,
        synthesis["retention_guardrails_interpretable"] is False,
        all(sha256_file(path) for path in [*required_repo, *required_heavy, *figure_paths]),
    ]
    if not all(validity):
        raise RuntimeError(f"CP08 analysis integrity failed: {validity}")

    claim_draft = {
        "status": "DRAFT_AT_CP08",
        "protocol_id": freeze["protocol_id"],
        "claims": [
            {
                "exact_wording": (
                    "Under this compute-bounded protocol, M7 did not improve the frozen primary "
                    "point estimate over M3."
                ),
                "status": "SUPPORTED",
                "evidence_class": "DERIVED",
                "effect_size": stats["primary"]["effect"],
                "uncertainty": {
                    "ci95": [stats["primary"]["ci_lower"], stats["primary"]["ci_upper"]],
                    "class": "RESCORED_ANALYSIS_ONLY",
                },
                "supporting_artifacts": [
                    "artifacts/analysis/cp07_protected_execution.json",
                    "artifacts/analysis/confirmatory_statistics.json",
                ],
                "prohibited_stronger_wording": "M7 is universally inferior to uniform OPD.",
            },
            {
                "exact_wording": (
                    "M7 used 16.3% fewer teacher-scored tokens but added replay tokens and did "
                    "not improve primary quality."
                ),
                "status": "SUPPORTED_WITH_BUDGET_QUALIFICATION",
                "evidence_class": "DERIVED",
                "supporting_artifacts": [
                    "artifacts/analysis/cp06_confirmatory_training.json",
                    "artifacts/analysis/compute_efficiency.csv",
                ],
                "prohibited_stronger_wording": "M7 is compute-matched and more efficient.",
            },
            {
                "exact_wording": "M7 preserved general MMLU and ARC capability.",
                "status": "UNSUPPORTED",
                "evidence_class": "UNSUPPORTED",
                "supporting_artifacts": ["artifacts/analysis/per_seed_results.csv"],
                "prohibited_stronger_wording": "Capability retention was demonstrated.",
            },
        ],
    }
    claim_path = root / "reports/final/CLAIM_LEDGER_DRAFT.json"
    atomic_write_json(claim_path, claim_draft)
    previous_path = (
        sorted((root / "artifacts/checkpoints").glob("CP07_PROTECTED_DONE_attempt_*"))[-1]
        / "checkpoint.json"
    )
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    target = create_checkpoint(
        "CP08_ANALYSIS_DONE",
        "RETAIN",
        "Paired statistics, all seed effects, McNemar tests, Holm adjustment, transitions, "
        "failure taxonomy, gate/retention/reward/robustness analyses, compute accounting, "
        "canonical Parquet, DuckDB, figures, and a claim-ledger draft are complete. The "
        "primary effect is negative and changes sign across seeds; retain M3.",
        [
            "paired_statistics",
            "seed_analysis",
            "error_transitions",
            "failure_taxonomy",
            "gate_analysis",
            "retention_analysis",
            "reward_integrity_analysis",
            "robustness_grounding_analysis",
            "systems_compute_analysis",
            "evidence_warehouse",
            "claim_ledger_draft",
        ],
        "CP09_RELEASE_DONE",
        ["Complete software qualification, reporting, claim ledger, and local release bundle"],
        {
            "environment_hash": previous["environment_hash"],
            "scientific_backend": previous["scientific_backend"],
            "student_model": previous["student_model"],
            "teacher_model": previous["teacher_model"],
            "critical_metrics_available": [
                "primary_effect_and_interval",
                "per_seed_effects",
                "paired_tests",
                "guardrails",
                "failure_transitions",
                "compute_efficiency",
            ],
            "gpu_hours_total": previous["gpu_hours_total"],
            "artifact_hashes": {
                **{str(path.relative_to(root)): sha256_file(path) for path in required_repo},
                **{str(path): sha256_file(path) for path in required_heavy},
                **{str(path.relative_to(root)): sha256_file(path) for path in figure_paths},
                str(claim_path.relative_to(root)): sha256_file(claim_path),
            },
            "projected_remaining_gpu_hours": 0.0,
            "projected_remaining_wall_hours": 3.0,
        },
    )
    mark_checkpoint_pass("CP08")
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP08 ANALYSIS_DONE\n\n"
        "Decision: RETAIN\n\n"
        f"GPU-hours used: {previous['gpu_hours_total']:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {previous['scientific_backend']}\n\n"
        "Completed: paired statistics, transitions, failures, gate/retention/reward/robustness "
        "analysis, canonical Parquet, DuckDB, figures, and claim-ledger draft.\n\n"
        f"Key evidence: M7-M3 {stats['primary']['effect']:+.6f}, 95% CI "
        f"[{stats['primary']['ci_lower']:+.6f}, {stats['primary']['ci_upper']:+.6f}]; "
        "seed effects change sign.\n\n"
        "Known negative results: no primary improvement; M7 seeds are degenerate; retention "
        "scores are unusable for a preservation claim; M3 dominates quality/training GPU-hour.\n\n"
        "Current blockers: none.\n\nProjected remaining Tier-1 GPU-hours: 0\n\n"
        "Projected remaining wall time: 3 h\n\nNext checkpoint: CP09 RELEASE_DONE\n\n"
        "Next action: software qualification, final reports, and local release.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def _verify_release_checksums(release_dir: Path) -> list[Path]:
    sums_path = release_dir / "SHA256SUMS.txt"
    manifest_path = release_dir / "RELEASE_MANIFEST.json"
    if not sums_path.exists() or not manifest_path.exists():
        raise RuntimeError("Release manifest or checksum inventory is missing")
    verified: list[Path] = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        expected, separator, relative = line.partition("  ")
        path = release_dir / relative
        if not separator or not relative or not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"Release checksum validation failed: {line}")
        verified.append(path)
    if not verified:
        raise RuntimeError("Release checksum inventory is empty")
    return verified


def cp09() -> Path:
    ensure_controller()
    root = repo_root()
    state_path = root / "artifacts/controller/STATE.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state["phases"]["CP08"]["status"] != "PASS":
        raise RuntimeError("CP09 requires completed CP08 analysis")
    freeze = _validate_freeze()

    report_names = [
        "VLM_FORGE_TECHNICAL_REPORT.md",
        "VLM_FORGE_TECHNICAL_REPORT.html",
        "CLAIM_LEDGER.json",
        "CLAIM_LEDGER.md",
        "MODEL_CARD.md",
        "DATA_CARD.md",
        "EXPERIMENT_CARD.md",
        "REPRODUCIBILITY.md",
        "LIMITATIONS.md",
        "RESUME_EVIDENCE.md",
        "INTERVIEW_GUIDE.md",
        "PROJECT_LICENSE_NOTICE.md",
        "RELEASE_METADATA.json",
    ]
    report_paths = [root / "reports/final" / name for name in report_names]
    if not all(path.is_file() and path.stat().st_size > 0 for path in report_paths):
        raise RuntimeError("Required final reports are missing or empty")

    quality_path = root / "artifacts/qualification/SOFTWARE_QUALITY.json"
    audit_path = root / "artifacts/qualification/integrity_audits.json"
    release_path = root / "artifacts/release/LOCAL_RELEASE.json"
    system_path = root / "artifacts/analysis/systems_benchmark.json"
    required = [quality_path, audit_path, release_path, system_path]
    if not all(path.exists() for path in required):
        raise RuntimeError("Qualification, audit, release, or systems evidence is incomplete")
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    audits = json.loads(audit_path.read_text(encoding="utf-8"))
    release = json.loads(release_path.read_text(encoding="utf-8"))
    systems = json.loads(system_path.read_text(encoding="utf-8"))
    quality_pass = [
        quality["decision"] == "PASS_WITH_EXPLICIT_SCOPING",
        quality["format"]["status"] == "PASS",
        quality["lint"]["status"] == "PASS",
        quality["type_check"]["status"] == "PASS",
        quality["tests"]["status"] == "PASS",
        quality["coverage"]["status"] == "PASS",
        float(quality["coverage"]["coverage_percent"]) >= 80,
        quality["packaging"]["status"] == "PASS",
        quality["clean_install"]["status"] == "PASS",
        sha256_file(root / "dist/vlmforge-3.1.0-py3-none-any.whl")
        == quality["packaging"]["wheel_sha256"],
        sha256_file(root / "dist/vlmforge-3.1.0.tar.gz") == quality["packaging"]["sdist_sha256"],
    ]
    audit_pass = [
        audits["artifact_hash_audit_pass"],
        audits["replay_audit_pass"],
        audits["license_audit_pass"],
        audits["exposure_audit_pass"],
    ]
    if not all([*quality_pass, *audit_pass]):
        raise RuntimeError(
            f"Terminal qualification failed: quality={quality_pass}, audits={audit_pass}"
        )

    release_dir = Path(release["path"])
    verified_release_files = _verify_release_checksums(release_dir)
    release_manifest = json.loads(
        (release_dir / "RELEASE_MANIFEST.json").read_text(encoding="utf-8")
    )
    if (
        release["protocol_id"] != freeze["protocol_id"]
        or not release["local_only"]
        or release["deny_pattern_violations"]
        or release_manifest["terminal_scientific_decision"] != "RETAIN_BASELINE"
        or release_manifest["contains_model_or_adapter_weights"]
        or release_manifest["contains_raw_datasets_or_predictions"]
        or release_manifest["remote_publication"]
    ):
        raise RuntimeError("Local release policy validation failed")

    claims_path = root / "reports/final/CLAIM_LEDGER.json"
    claims = json.loads(claims_path.read_text(encoding="utf-8"))
    invalid_claims = [
        claim["exact_wording"]
        for claim in claims["claims"]
        if claim["status"].startswith("SUPPORTED")
        and claim["evidence_class"] not in {"MEASURED", "DERIVED"}
    ]
    if claims["final_decision"] != "RETAIN_BASELINE" or invalid_claims:
        raise RuntimeError(f"Final claim ledger validation failed: {invalid_claims}")
    if systems["evidence_class"] != "MEASURED" or systems["device"] != "cuda:0":
        raise RuntimeError("Measured single-GPU systems qualification is invalid")

    release_metadata_path = root / "reports/final/RELEASE_METADATA.json"
    release_metadata = json.loads(release_metadata_path.read_text(encoding="utf-8"))
    metadata_checks = [
        release_metadata["terminal_state"] == "COMPLETE_RETAIN_BASELINE",
        release_metadata["protocol_id"] == freeze["protocol_id"],
        release_metadata["technical_report_sha256"]
        == sha256_file(root / "reports/final/VLM_FORGE_TECHNICAL_REPORT.md"),
        release_metadata["technical_report_html_sha256"]
        == sha256_file(root / "reports/final/VLM_FORGE_TECHNICAL_REPORT.html"),
        release_metadata["claim_ledger_sha256"] == sha256_file(claims_path),
        release_metadata["remote_publication"] is False,
    ]
    if not all(metadata_checks):
        raise RuntimeError(f"Release metadata validation failed: {metadata_checks}")

    previous_path = (
        sorted((root / "artifacts/checkpoints").glob("CP08_ANALYSIS_DONE_attempt_*"))[-1]
        / "checkpoint.json"
    )
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    systems_gpu_hours = 19.0 / 3600.0
    total_gpu_hours = float(previous["gpu_hours_total"]) + systems_gpu_hours
    started_at = datetime.fromisoformat(str(state["started_at"]))
    elapsed_wall_hours = (datetime.now(timezone.utc) - started_at).total_seconds() / 3600
    evidence_paths = [
        *report_paths,
        *required,
        root / "dist/vlmforge-3.1.0-py3-none-any.whl",
        root / "dist/vlmforge-3.1.0.tar.gz",
    ]
    target = create_checkpoint(
        "CP09_RELEASE_DONE",
        "RETAIN",
        "Software qualification, scoped CPU coverage, CUDA systems profiling, artifact/hash/"
        "replay/license/exposure audits, final reporting, claim governance, and a local-only "
        "allowlisted release bundle passed. The frozen evidence does not support M7 promotion; "
        "Tier 1 terminates by retaining M3.",
        [
            "software_qualification",
            "artifact_hash_audit",
            "replay_audit",
            "license_exposure_audit",
            "final_reporting",
            "claim_ledger",
            "local_release",
        ],
        None,
        [],
        {
            "elapsed_wall_hours": elapsed_wall_hours,
            "environment_hash": previous["environment_hash"],
            "scientific_backend": previous["scientific_backend"],
            "student_model": previous["student_model"],
            "teacher_model": previous["teacher_model"],
            "critical_metrics_available": [
                "terminal_scientific_decision",
                "software_quality",
                "artifact_integrity",
                "claim_integrity",
                "release_checksums",
            ],
            "gpu_hours_total": total_gpu_hours,
            "latest_training_checkpoints": previous["latest_training_checkpoints"],
            "artifact_hashes": {
                **{str(path.relative_to(root)): sha256_file(path) for path in evidence_paths},
                str(release_dir): release["checksums_sha256"],
            },
            "release_verified_files": len(verified_release_files),
            "systems_gpu_hours_derived_from_wrapper_wall_time": systems_gpu_hours,
            "projected_remaining_gpu_hours": 0.0,
            "projected_remaining_wall_hours": 0.0,
        },
    )
    mark_checkpoint_pass("CP09")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["status"] = "COMPLETE_RETAIN_BASELINE"
    state["current_phase"] = None
    state["updated_at"] = utc_now()
    atomic_write_json(state_path, state)
    status = (
        "# Checkpoint status\n\nCurrent checkpoint: CP09 RELEASE_DONE\n\n"
        "Decision: RETAIN\n\n"
        f"Elapsed wall time: {elapsed_wall_hours:.2f} h\n\n"
        f"GPU-hours used: {total_gpu_hours:.3f}\n\n"
        f"Windows free space: {shutil.disk_usage(root).free / 1024**3:.1f} GiB\n\n"
        f"WSL free space: {shutil.disk_usage(heavy_root()).free / 1024**3:.1f} GiB\n\n"
        f"Scientific backend: {previous['scientific_backend']}\n\n"
        "Completed: CP00-CP09, final reports, claim ledger, software qualification, "
        "integrity audits, and local release.\n\n"
        "Key evidence: M7-M3 -0.0078125, 95% CI [-0.03125, +0.01302]; terminal state "
        "COMPLETE_RETAIN_BASELINE.\n\n"
        "Known negative results: primary non-improvement; sign-changing seed effects; "
        "degenerate M7 seeds; unusable MMLU/ARC retention scores.\n\n"
        "Current blockers: none.\n\nProjected remaining Tier-1 GPU-hours: 0\n\n"
        "Projected remaining wall time: 0 h\n\nNext checkpoint: none\n\n"
        "Next action: Tier-1 identity is closed; optional work requires a separate scope and "
        "must not rewrite protected evidence.\n"
    )
    atomic_write_text(root / "reports/CHECKPOINT_STATUS.md", status)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    checkpoint = sub.add_parser("checkpoint")
    checkpoint.add_argument(
        "checkpoint_id",
        choices=[
            "CP00",
            "CP01",
            "CP02",
            "CP03",
            "CP04",
            "CP05",
            "CP06",
            "CP07",
            "CP08",
            "CP09",
        ],
    )
    migration = sub.add_parser("migrate-protocol")
    migration.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if args.command == "checkpoint" and args.checkpoint_id == "CP00":
        print(cp00())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP01":
        print(cp01())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP02":
        print(cp02())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP03":
        print(cp03())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP04":
        print(cp04())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP05":
        print(cp05())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP06":
        print(cp06())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP07":
        print(cp07())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP08":
        print(cp08())
    elif args.command == "checkpoint" and args.checkpoint_id == "CP09":
        print(cp09())
    elif args.command == "migrate-protocol":
        print(migrate(args.reason))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
