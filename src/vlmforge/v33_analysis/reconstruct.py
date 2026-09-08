from __future__ import annotations

import importlib.metadata
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from vlmforge.v33_analysis.constants import (
    ART,
    HEAVY,
    ROOT,
    SEED,
    SOURCE_COMMIT,
    SOURCE_PROTOCOL_ID,
    SOURCE_TAG,
    V33_HEAVY,
)
from vlmforge.v33_analysis.io import (
    canonical_hash,
    checkpoint,
    ensure_roots,
    git,
    identity,
    now,
    read_json,
    sha256_file,
    write_json,
)
from vlmforge.v33_analysis.metrics import curvature, material_state, ranked, sign_value

EXPECTED = {
    "raw": "2f51ddee57eaf77b74d7e9fe2077cbbbc87cf640149a1af908e792bb50c1f765",
    "parquet": "c3794dccf29b623f4696f3fa6fcef5971ca63a9ecb6a49c661802076ffdc0d60",
    "duckdb": "21df7a3d616ffdc4a04351fea1c48f4ce805815ae19e40ff9c9b2bb45f594bd8",
    "mapping": "074f778688cb71e25140eaead578a5309a041068de89049a074ba760a9874059",
    "development": "7ff069bdf121dddeafe1a1104750507b67e53553c4083db3bfd5510cec0dae91",
}
HISTORICAL_PATHS = [
    "artifacts/v3.3",
    "reports/v3.3",
    "research/v3.3",
    "configs/v3.3",
    "data/manifests/v3.3",
    "src/vlmforge/v33",
    "VLMFORGE_CODEX_MASTER_V3_3.md",
    "artifacts/v3.2",
    "reports/v3.2",
    "research/v3.2",
    "src/vlmforge/v32",
]


def _packages() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name in [
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "patsy",
        "scikit-learn",
        "matplotlib",
        "networkx",
        "duckdb",
        "pyarrow",
    ]:
        dist = importlib.metadata.distribution(name)
        licenses = [
            Path(str(dist.locate_file(p)))
            for p in (dist.files or [])
            if "license" in str(p).lower()
        ]
        license_file = next((p for p in licenses if p.is_file()), None)
        metadata: Any = dist.metadata
        result[name] = {
            "version": dist.version,
            "declared_license": metadata.get("License-Expression") or metadata.get("License") or "",
            "license_file": str(license_file) if license_file else None,
            "license_sha256": sha256_file(license_file) if license_file else None,
        }
    return result


def source_files() -> list[Path]:
    return (
        sorted((ROOT / "src/vlmforge/v33_analysis").glob("*.py"))
        + sorted((ROOT / "tests/v3_3_analysis_supplement").glob("*.py"))
        + [
            ROOT / "VLMFORGE_V3_3_ADVANCED_ANALYSIS_SUPPLEMENT_MASTER.md",
            ROOT / "research/v3.3-analysis-supplement/protocol.yaml",
        ]
    )


def verify_and_manifest() -> dict[str, Any]:
    ensure_roots()
    if git("rev-parse", "--show-toplevel") != str(ROOT):
        raise RuntimeError("Repository identity mismatch")
    if git("rev-parse", f"{SOURCE_TAG}^{{}}") != SOURCE_COMMIT:
        raise RuntimeError("V3.3 tag mismatch")
    expected_tags = {
        "vlm-forge-v3.1.0": "9b8f8b4cef07ce07deb9c8aa0a1d530f27bd6971",
        "vlm-forge-v3.2.0": "0e5c1d794c9e4dc0792e0e80bc7e1ac6c8969fb4",
        SOURCE_TAG: SOURCE_COMMIT,
    }
    for tag, digest in expected_tags.items():
        if git("rev-parse", f"{tag}^{{}}") != digest:
            raise RuntimeError(f"Historical tag changed: {tag}")
    terminal = read_json(ROOT / "artifacts/v3.3/TERMINAL_STATE.json")
    if (
        terminal["terminal_state"] != "COMPLETE_ITERATE_NEW_PROTOCOL"
        or terminal["failed_scientific_gate"] != "V33-CP02"
    ):
        raise RuntimeError("Archived V3.3 terminal identity changed")
    raw_path = V33_HEAVY / "utility/direct_utility.jsonl"
    parquet_path = V33_HEAVY / "utility/canonical.parquet"
    duckdb_path = V33_HEAVY / "utility/canonical.duckdb"
    development = read_json(ROOT / "artifacts/v3.3/data/DEVELOPMENT.json")
    data_root = Path(development["path"])
    mapping_path = data_root / "NEIGHBORHOODS.json"
    checksums = {
        "raw": sha256_file(raw_path),
        "parquet": sha256_file(parquet_path),
        "duckdb": sha256_file(duckdb_path),
        "mapping": sha256_file(mapping_path),
        "development": sha256_file(data_root / "rows.parquet"),
    }
    if checksums != EXPECTED:
        raise RuntimeError(f"Source hash mismatch: {checksums}")
    raw = [json.loads(line) for line in raw_path.read_text().splitlines()]
    mappings = read_json(mapping_path)["mappings"]
    archived = pd.read_parquet(parquet_path)
    con = duckdb.connect(str(duckdb_path), read_only=True)
    archived_db = con.execute("SELECT * FROM direct_utility").fetchdf()
    con.close()
    if not (len(raw) == len(mappings) == len(archived) == len(archived_db) == 384):
        raise RuntimeError("Source row count mismatch")
    if [r["candidate_id"] for r in raw] != [m["candidate_id"] for m in mappings]:
        raise RuntimeError("Candidate/mapping order mismatch")
    if not archived.equals(archived_db) or [json.loads(x) for x in archived.raw_record_json] != raw:
        raise RuntimeError("Raw/Parquet/DuckDB mismatch")
    development_rows = pd.read_parquet(data_root / "rows.parquet")
    if len(development_rows) != 9000:
        raise RuntimeError("Development count mismatch")
    for row in development_rows.itertuples():
        if sha256_file(Path(str(row.image_path))) != row.image_sha256:
            raise RuntimeError(f"Development image hash mismatch: {row.example_id}")
    freeze = read_json(ROOT / "artifacts/v3.3/utility/PREMEASUREMENT_FREEZE.json")
    for name, digest in freeze["hashes"].items():
        if sha256_file(Path(name)) != digest:
            raise RuntimeError(f"Frozen source changed: {name}")
    if git("diff", SOURCE_COMMIT, "--", *HISTORICAL_PATHS):
        raise RuntimeError("Historical scientific paths changed")
    if (V33_HEAVY / "protected").exists():
        raise RuntimeError("Protected namespace unexpectedly exists")
    analysis_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in source_files()}
    manifest = {
        **identity(),
        "timestamp": now(),
        "source_v33_tag": SOURCE_TAG,
        "source_v33_commit": SOURCE_COMMIT,
        "source_v33_protocol_id": SOURCE_PROTOCOL_ID,
        "raw_utility_sha256": checksums["raw"],
        "canonical_parquet_sha256": checksums["parquet"],
        "canonical_duckdb_sha256": checksums["duckdb"],
        "mapping_sha256": checksums["mapping"],
        "development_data_identity": {
            "rows": 9000,
            "rows_sha256": checksums["development"],
            "unique_images_replayed": 9000,
        },
        "analysis_source_hashes": analysis_hashes,
        "analysis_source_sha256": canonical_hash(analysis_hashes),
        "package_versions_and_licenses": _packages(),
        "analysis_seed": SEED,
        "workers": min(8, max(1, (os.cpu_count() or 1) - 2)),
        "raw_parquet_duckdb_exact_equality": True,
        "candidate_order_and_mapping_exact": True,
        "frozen_source_hashes_replayed": len(freeze["hashes"]),
        "historical_tags_replayed": expected_tags,
        "protected_namespace_absent": True,
        "new_scientific_gpu_work": False,
        "new_model_inference_or_training": False,
        "gpu_owner_log_sha256_before_supplement_analysis": sha256_file(
            Path("/home/bjw-0/vlm-forge-heavy/logs/gpu-owner.log")
        ),
    }
    path = ART / "SOURCE_EVIDENCE_MANIFEST.json"
    write_json(path, manifest)
    checkpoint(
        "AS-CP00_ARCHIVE_SOURCE_VALID",
        {
            "historical_tag_hash_replay": True,
            "source_evidence_exact": True,
            "rows_384_exact": True,
            "no_protected_access": True,
        },
        [path],
    )
    return manifest


def _decode_rollouts(
    raw: list[dict[str, Any]], answers: dict[str, str]
) -> dict[str, tuple[str, bool]]:
    from transformers import AutoProcessor

    from vlmforge.v32.stochastic import STUDENT_PATH

    processor = AutoProcessor.from_pretrained(STUDENT_PATH, local_files_only=True)  # type: ignore[no-untyped-call]
    result: dict[str, tuple[str, bool]] = {}
    for record in raw:
        ids = record["rollout_token_ids"][0]
        text = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        expected = answers[record["candidate_id"]].strip()
        result[record["candidate_id"]] = (text, text.lower() == expected.lower())
    return result


def reconstruct(manifest: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = [
        json.loads(line)
        for line in (V33_HEAVY / "utility/direct_utility.jsonl").read_text().splitlines()
    ]
    development = read_json(ROOT / "artifacts/v3.3/data/DEVELOPMENT.json")
    data_root = Path(development["path"])
    rows = pd.read_parquet(data_root / "rows.parquet").set_index("example_id", drop=False)
    reuse = Counter(n for r in raw for n in r["neighborhood_ids"])
    answers = {str(i): str(a) for i, a in zip(rows.example_id, rows.answer, strict=True)}
    decoded = _decode_rollouts(raw, answers)
    output: list[dict[str, Any]] = []
    for record in raw:
        cid = record["candidate_id"]
        row = rows.loc[cid]
        small = record["scales"]["eta_small"]
        reference = record["scales"]["eta_reference"]
        feature = record["features"]
        counts = [reuse[x] for x in record["neighborhood_ids"]]
        output.append(
            {
                **identity(),
                "candidate_id": cid,
                "task_family": str(row.task_family),
                "difficulty": str(row.difficulty),
                "layout": int(row.layout),
                "gate_split": record["gate_split"],
                "template_family": str(row.template_family),
                "candidate_seed": int(record["candidate_seed"]),
                "same_task_neighbor_count": int(reference["same_task_neighbors"]),
                "neighborhood_ids": record["neighborhood_ids"],
                "neighborhood_hash": record["neighborhood_hash"],
                "mean_neighbor_reuse": float(np.mean(counts)),
                "max_neighbor_reuse": int(max(counts)),
                "u_small": float(small["u_local"]),
                "u_reference": float(reference["u_local"]),
                "sign_small": sign_value(float(small["u_local"])),
                "sign_reference": sign_value(float(reference["u_local"])),
                "material_state_small": material_state(float(small["u_local"])),
                "material_state_reference": material_state(float(reference["u_local"])),
                "kd_loss": float(record["kd_loss"]),
                "kd_gradient_norm": float(record["kd_gradient_norm"]),
                "student_entropy": float(feature["student_entropy"]),
                "teacher_entropy": float(feature["teacher_entropy"]),
                "student_teacher_jsd": float(feature["student_teacher_jsd"]),
                "student_margin": float(feature["student_margin"]),
                "teacher_margin": float(feature["teacher_margin"]),
                "first_token_agreement": float(feature["first_token_agreement"]),
                "gradient_alignment": float(feature["gradient_alignment"]),
                "gradient_projection": float(feature["gradient_projection"]),
                "ground_truth_loss": float(feature["ground_truth_loss"]),
                "teacher_correct_diagnostic": bool(record["teacher_correct_diagnostic"]),
                "completion_length": int(feature["completion_length"]),
                "elapsed_seconds": float(record["elapsed_seconds"]),
                "update_norm_small": float(small["update_norm"]),
                "update_norm_reference": float(reference["update_norm"]),
                "mean_confidence_delta_small": float(small["mean_confidence_delta"]),
                "mean_confidence_delta_reference": float(reference["mean_confidence_delta"]),
                "student_rollout_text": decoded[cid][0],
                "student_rollout_correct_diagnostic": decoded[cid][1],
                "student_rollout_correct_method": (
                    "archived_token_ids_decode_only_exact_casefolded_answer_match_"
                    "no_model_inference"
                ),
            }
        )
    candidate = pd.DataFrame(output)
    candidate["rank_small"] = ranked(candidate.u_small)
    candidate["rank_reference"] = ranked(candidate.u_reference)
    candidate["rank_shift"] = candidate.rank_reference - candidate.rank_small
    candidate["absolute_rank_shift"] = candidate.rank_shift.abs()
    candidate["sign_flip"] = candidate.sign_small != candidate.sign_reference
    candidate["material_transition"] = (
        candidate.material_state_small + "_to_" + candidate.material_state_reference
    )
    curve = curvature(candidate.u_small, candidate.u_reference)
    candidate = pd.concat([candidate, curve], axis=1)
    candidate["source_manifest_sha256"] = sha256_file(ART / "SOURCE_EVIDENCE_MANIFEST.json")
    pair_rows: list[dict[str, Any]] = []
    feature_columns = [
        "student_entropy",
        "teacher_entropy",
        "student_teacher_jsd",
        "student_margin",
        "teacher_margin",
        "first_token_agreement",
        "gradient_alignment",
        "gradient_projection",
        "ground_truth_loss",
        "teacher_correct_diagnostic",
        "completion_length",
        "kd_loss",
        "kd_gradient_norm",
    ]
    indexed = candidate.set_index("candidate_id")
    for record in raw:
        c = indexed.loc[record["candidate_id"]]
        for scale_name in ["eta_small", "eta_reference"]:
            scale = record["scales"][scale_name]
            for neighbor_id, pre, post in zip(
                record["neighborhood_ids"], scale["pre_losses"], scale["post_losses"], strict=True
            ):
                neighbor = rows.loc[neighbor_id]
                item: dict[str, Any] = {
                    **identity(),
                    "source_manifest_sha256": c.source_manifest_sha256,
                    "candidate_id": record["candidate_id"],
                    "neighbor_id": neighbor_id,
                    "candidate_task": c.task_family,
                    "neighbor_task": str(neighbor.task_family),
                    "candidate_difficulty": c.difficulty,
                    "neighbor_difficulty": str(neighbor.difficulty),
                    "candidate_layout": int(c.layout),
                    "same_task": c.task_family == neighbor.task_family,
                    "same_difficulty": c.difficulty == neighbor.difficulty,
                    "eta_name": scale_name,
                    "eta": float(scale["eta"]),
                    "pre_loss": float(pre),
                    "post_loss": float(post),
                    "delta_ce": float(pre) - float(post),
                    "neighbor_reuse_count": reuse[neighbor_id],
                }
                item.update({name: c[name] for name in feature_columns})
                pair_rows.append(item)
    pair = pd.DataFrame(pair_rows)
    replay = pair.groupby(["candidate_id", "eta_name"], sort=False).delta_ce.mean().unstack()
    joined = indexed.join(replay, rsuffix="_replay")
    maximum_error = max(
        float((joined.u_small - joined.eta_small).abs().max()),
        float((joined.u_reference - joined.eta_reference).abs().max()),
    )
    if len(candidate) != 384 or len(pair) != 6144 or maximum_error > 1e-12:
        raise RuntimeError(
            f"Canonical reconstruction failed: {len(candidate)}, {len(pair)}, {maximum_error}"
        )
    canonical = HEAVY / "canonical"
    candidate.to_parquet(canonical / "candidate.parquet", index=False)
    pair.to_parquet(canonical / "candidate_neighbor_scale.parquet", index=False)
    con = duckdb.connect(str(canonical / "supplement.duckdb"))
    con.execute("CREATE OR REPLACE TABLE candidate AS SELECT * FROM candidate")
    con.execute("CREATE OR REPLACE TABLE candidate_neighbor_scale AS SELECT * FROM pair")
    con.close()
    record = {
        **identity(),
        "timestamp": now(),
        "candidate_rows": len(candidate),
        "pair_rows": len(pair),
        "maximum_pair_to_candidate_aggregation_error": maximum_error,
        "candidate_parquet_sha256": sha256_file(canonical / "candidate.parquet"),
        "pair_parquet_sha256": sha256_file(canonical / "candidate_neighbor_scale.parquet"),
        "duckdb_sha256": sha256_file(canonical / "supplement.duckdb"),
        "student_correct_diagnostic_supported": True,
        "student_correct_method": "decode archived rollout IDs only; no model forward pass",
    }
    record_path = ART / "CANONICAL_RECONSTRUCTION.json"
    write_json(record_path, record)
    checkpoint(
        "AS-CP01_CANONICAL_RECONSTRUCTION_VALID",
        {
            "candidate_384": len(candidate) == 384,
            "pair_6144": len(pair) == 6144,
            "aggregate_replay": maximum_error <= 1e-12,
        },
        [record_path],
    )
    return candidate, pair
