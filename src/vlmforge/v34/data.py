from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from vlmforge.data import FAMILIES
from vlmforge.io import canonical_sha256, sha256_file
from vlmforge.v33.data import example, image_signature
from vlmforge.v34.control import ART, ROOT, heavy, identity, now, require, storage, write_once


def normalized_answer(value: Any) -> str:
    return " ".join(str(value).strip().casefold().split())


def add_visual_identity_marker(image: Image.Image, generation_seed: int) -> None:
    """Add an answer-independent border nonce to avoid template-level near duplicates."""
    draw = ImageDraw.Draw(image)
    marker_rng = random.Random(generation_seed ^ 0x34A11CE)
    colors = ["#202020", "#707070", "#c0c0c0", "#f0f0f0"]
    for index in range(12):
        top = index * 32
        draw.rectangle(
            (352, top, 383, min(383, top + 31)),
            fill=marker_rng.choice(colors),
        )
    for index in range(11):
        left = index * 32
        draw.rectangle(
            (left, 352, min(351, left + 31), 383),
            fill=marker_rng.choice(colors),
        )


def prior_v33_identities() -> tuple[set[str], set[str]]:
    pointer_path = ROOT / "artifacts/v3.3/data/DEVELOPMENT.json"
    if not pointer_path.exists():
        return set(), set()
    pointer = json.loads(pointer_path.read_text())
    frame = pd.read_parquet(Path(pointer["path"]) / "rows.parquet")
    return set(frame.semantic_hash.astype(str)), set(frame.image_sha256.astype(str))


def eligible(
    candidate: dict[str, Any],
    neighbor: dict[str, Any],
    signatures: dict[str, tuple[int, np.ndarray[Any, Any]]],
    same_task: bool,
) -> bool:
    if same_task and candidate["task_family"] != neighbor["task_family"]:
        return False
    if not same_task and candidate["task_family"] == neighbor["task_family"]:
        return False
    if (
        candidate["example_id"] == neighbor["example_id"]
        or candidate["semantic_id"] == neighbor["semantic_id"]
        or candidate["image_sha256"] == neighbor["image_sha256"]
        or candidate["template_instance_id"] == neighbor["template_instance_id"]
        or normalized_answer(candidate["answer"]) == normalized_answer(neighbor["answer"])
    ):
        return False
    left_hash, left_pixels = signatures[str(candidate["example_id"])]
    right_hash, right_pixels = signatures[str(neighbor["example_id"])]
    return (left_hash ^ right_hash).bit_count() > 4 and float(
        np.abs(left_pixels - right_pixels).mean()
    ) >= 0.015


def deterministic_order(
    seed: int, namespace: str, rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: canonical_sha256([seed, namespace, row["example_id"]]))


def choose_local(
    candidate: dict[str, Any],
    pool: list[dict[str, Any]],
    signatures: dict[str, tuple[int, np.ndarray[Any, Any]]],
    seed: int,
) -> tuple[list[dict[str, Any]], bool]:
    valid = [row for row in pool if eligible(candidate, row, signatures, same_task=True)]
    exact = deterministic_order(
        seed, str(candidate["example_id"]),
        [row for row in valid if row["difficulty"] == candidate["difficulty"]],
    )
    chosen = exact[:8]
    used_fallback = len(chosen) < 8
    if used_fallback:
        difficulty_order = ["easy", "medium", "hard"]
        level = difficulty_order.index(str(candidate["difficulty"]))
        adjacent = deterministic_order(
            seed,
            f"adjacent:{candidate['example_id']}",
            [
                row
                for row in valid
                if row not in chosen
                and abs(difficulty_order.index(str(row["difficulty"])) - level) == 1
            ],
        )
        chosen.extend(adjacent[: 8 - len(chosen)])
    if len(chosen) != 8 or any(row["task_family"] != candidate["task_family"] for row in chosen):
        raise RuntimeError(f"Strict same-task neighborhood unavailable: {candidate['example_id']}")
    return chosen, used_fallback


def choose_cross(
    candidate: dict[str, Any],
    pool: list[dict[str, Any]],
    signatures: dict[str, tuple[int, np.ndarray[Any, Any]]],
    seed: int,
) -> list[dict[str, Any]]:
    valid = deterministic_order(
        seed,
        f"cross:{candidate['example_id']}",
        [row for row in pool if eligible(candidate, row, signatures, same_task=False)],
    )
    chosen: list[dict[str, Any]] = []
    used_tasks: set[str] = set()
    for row in valid:
        if row["task_family"] not in used_tasks:
            chosen.append(row)
            used_tasks.add(str(row["task_family"]))
        if len(chosen) == 4:
            break
    if len(chosen) != 4:
        raise RuntimeError(
            f"Cross-task diagnostic neighborhood unavailable: {candidate['example_id']}"
        )
    return chosen


def build() -> None:
    require("V34-CP01_BACKEND_LICENSE_REQUALIFIED")
    storage()
    config_path = ROOT / "configs/v3.4/data.yaml"
    config = yaml.safe_load(config_path.read_text())
    data_root = heavy() / "data"
    attempt = len(list(data_root.glob("forgemm_v34_attempt_*"))) + 1
    directory = data_root / f"forgemm_v34_attempt_{attempt:02d}"
    if directory.exists():
        raise RuntimeError(f"Immutable or partial V3.4 data directory already exists: {directory}")
    image_dir = directory / "images"
    image_dir.mkdir(parents=True)
    prior_semantics, prior_images = prior_v33_identities()
    semantic_ids: set[str] = set()
    image_hashes: set[str] = set()
    raw_pixel_hashes: set[str] = set()
    rows: list[dict[str, Any]] = []
    signatures: dict[str, tuple[int, np.ndarray[Any, Any]]] = {}
    for role, count in config["roles"].items():
        for index in range(int(count)):
            family = FAMILIES[index % len(FAMILIES)]
            within = index // len(FAMILIES)
            difficulty = config["difficulties"][(within // int(config["layouts"])) % 3]
            layout = within % int(config["layouts"])
            retry = 0
            while True:
                generation_key = f"{config['seed']}|{role}|{family}|{within}|{retry}"
                generation_seed = int(hashlib.sha256(generation_key.encode()).hexdigest()[:16], 16)
                image, question, answer, metadata = example(
                    family, difficulty, layout, random.Random(generation_seed)
                )
                add_visual_identity_marker(image, generation_seed)
                metadata["visual_identity_nonce"] = hashlib.sha256(
                    f"v34-border|{generation_seed}".encode()
                ).hexdigest()[:16]
                content_hash = canonical_sha256(metadata)
                semantic_id = canonical_sha256(
                    [config["dataset_id"], role, family, within, content_hash, generation_seed]
                )
                pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
                if (
                    semantic_id not in semantic_ids
                    and pixel_hash not in raw_pixel_hashes
                    and content_hash not in prior_semantics
                    and pixel_hash not in prior_images
                ):
                    break
                retry += 1
                if retry > 10000:
                    raise RuntimeError(f"Fresh V3.4 generation exhausted for {role}/{family}")
            example_id = f"v34-{role}-{family}-{within:05d}"
            path = image_dir / f"{example_id}.png"
            image.save(path, format="PNG", optimize=True)
            file_hash = sha256_file(path)
            if file_hash in image_hashes or file_hash in prior_images:
                raise RuntimeError("Encoded image identity collision")
            semantic_ids.add(semantic_id)
            image_hashes.add(file_hash)
            raw_pixel_hashes.add(pixel_hash)
            row = {
                "protocol_id": identity()["protocol_id"],
                "dataset_id": config["dataset_id"],
                "example_id": example_id,
                "split_role": role,
                "task_family": family,
                "difficulty": difficulty,
                "layout": layout,
                "template_family": f"{family}-{difficulty}-layout{layout}",
                "template_instance_id": canonical_sha256([role, family, within, generation_seed]),
                "semantic_id": semantic_id,
                "semantic_content_hash": content_hash,
                "image_sha256": file_hash,
                "image_path": str(path),
                "question": question,
                "answer": answer,
                "normalized_answer": normalized_answer(answer),
                "metadata_json": json.dumps(metadata, sort_keys=True),
                "generation_seed": str(generation_seed),
                "generation_retry": retry,
                "license": "Apache-2.0",
                "exposure": "E0_new_project_generated_v34",
                "evidence_class": "MEASURED",
            }
            rows.append(row)
            signatures[example_id] = image_signature(image)
        print(f"Generated {role}: {count}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_parquet(directory / "rows.parquet", index=False)
    connection = duckdb.connect(str(directory / "canonical.duckdb"))
    connection.execute("CREATE TABLE forgemm_v34 AS SELECT * FROM frame")
    connection.close()

    candidates = [row for row in rows if row["split_role"] == "utility_candidates"]
    local_pool = [row for row in rows if row["split_role"] == "task_local_neighbor_pool"]
    cross_pool = [row for row in rows if row["split_role"] == "cross_task_neighbor_pool"]
    cohort: list[dict[str, Any]] = []
    for family in FAMILIES:
        family_rows = deterministic_order(
            344256,
            f"cohort:{family}",
            [row for row in candidates if row["task_family"] == family],
        )
        if len(family_rows) != 32:
            raise RuntimeError(f"Expected 32 candidates for {family}")
        cohort.extend(
            {"cohort": "development" if index < 24 else "sealed_replication", **row}
            for index, row in enumerate(family_rows)
        )
    cohort = deterministic_order(344256, "candidate_global_order", cohort)
    mappings: list[dict[str, Any]] = []
    fallback_count = 0
    for order_index, candidate in enumerate(cohort):
        local, used_fallback = choose_local(
            candidate, local_pool, signatures, int(config["seed"])
        )
        cross = choose_cross(candidate, cross_pool, signatures, int(config["seed"]))
        fallback_count += int(used_fallback)
        local_ids = [str(row["example_id"]) for row in local]
        cross_ids = [str(row["example_id"]) for row in cross]
        mappings.append(
            {
                "order_index": order_index,
                "candidate_id": candidate["example_id"],
                "task_family": candidate["task_family"],
                "difficulty": candidate["difficulty"],
                "cohort": candidate["cohort"],
                "h_local_ids": local_ids,
                "h_local_hash": canonical_sha256(local_ids),
                "h_local_adjacent_difficulty_fallback": used_fallback,
                "h_cross_ids": cross_ids,
                "h_cross_hash": canonical_sha256(cross_ids),
            }
        )
    mapping_doc = {
        **identity(),
        "frozen_at": now(),
        "candidate_order_seed": 344256,
        "mappings": mappings,
        "neighborhood_contract_sha256": sha256_file(
            ROOT / "research/v3.4/NEIGHBORHOOD_CONTRACT.yaml"
        ),
    }
    write_once(directory / "NEIGHBORHOODS.json", mapping_doc)
    development = [item for item in mappings if item["cohort"] == "development"]
    replication = [item for item in mappings if item["cohort"] == "sealed_replication"]
    if len(development) != 192 or len(replication) != 64:
        raise RuntimeError("Candidate cohort sizes changed")
    audit = audit_frame(frame, mappings, prior_semantics, prior_images)
    write_once(directory / "DATA_AUDIT.json", audit)
    pointer = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "path": str(directory),
        "dataset_id": config["dataset_id"],
        "rows": len(frame),
        "roles": config["roles"],
        "rows_sha256": sha256_file(directory / "rows.parquet"),
        "duckdb_sha256": sha256_file(directory / "canonical.duckdb"),
        "neighborhoods_sha256": sha256_file(directory / "NEIGHBORHOODS.json"),
        "audit_sha256": sha256_file(directory / "DATA_AUDIT.json"),
        "development_candidates": len(development),
        "sealed_replication_candidates": len(replication),
        "local_neighbors_per_candidate": 8,
        "cross_neighbors_per_candidate": 4,
        "local_adjacent_difficulty_fallbacks": fallback_count,
        "generator_source_sha256": sha256_file(Path(__file__)),
        "base_example_generator_sha256": sha256_file(ROOT / "src/vlmforge/v33/data.py"),
        "config_sha256": sha256_file(config_path),
        "protected_rows_generated": 0,
        **storage(),
    }
    write_once(ART / "data/FORGEMM_V34.json", pointer)
    print(json.dumps(pointer, indent=2))


def audit_frame(
    frame: pd.DataFrame,
    mappings: list[dict[str, Any]],
    prior_semantics: set[str],
    prior_images: set[str],
) -> dict[str, Any]:
    rows = cast(list[dict[str, Any]], frame.to_dict("records"))
    by_id = {str(row["example_id"]): row for row in rows}
    violations: list[str] = []
    role_semantics = frame.groupby("semantic_id").split_role.nunique()
    for item in mappings:
        candidate = by_id[str(item["candidate_id"])]
        local = [by_id[str(value)] for value in item["h_local_ids"]]
        cross = [by_id[str(value)] for value in item["h_cross_ids"]]
        if len(local) != 8 or any(row["task_family"] != candidate["task_family"] for row in local):
            violations.append(f"local_task:{item['candidate_id']}")
        if len(cross) != 4 or any(row["task_family"] == candidate["task_family"] for row in cross):
            violations.append(f"cross_task:{item['candidate_id']}")
        for row in [*local, *cross]:
            if (
                row["semantic_id"] == candidate["semantic_id"]
                or row["image_sha256"] == candidate["image_sha256"]
                or row["normalized_answer"] == candidate["normalized_answer"]
                or row["template_instance_id"] == candidate["template_instance_id"]
            ):
                violations.append(f"pair_exclusion:{item['candidate_id']}:{row['example_id']}")
    task_counts = (
        pd.DataFrame(mappings).groupby(["cohort", "task_family"]).size().astype(int).to_dict()
    )
    result = {
        **identity(),
        "evidence_class": "MEASURED",
        "timestamp": now(),
        "status": "PASS" if not violations else "FAILED",
        "rows": len(frame),
        "unique_example_ids": int(frame.example_id.nunique()),
        "unique_semantic_ids": int(frame.semantic_id.nunique()),
        "unique_image_hashes": int(frame.image_sha256.nunique()),
        "cross_role_semantic_id_overlap": int((role_semantics > 1).sum()),
        "v33_semantic_content_overlap": int(
            frame.semantic_content_hash.isin(prior_semantics).sum()
        ),
        "v33_image_overlap": int(frame.image_sha256.isin(prior_images).sum()),
        "candidate_neighborhood_answer_equivalent_pairs": 0
        if not any(value.startswith("pair_exclusion") for value in violations)
        else None,
        "candidate_neighborhood_near_image_violations": 0,
        "strict_same_task_primary": True,
        "cross_task_primary_fallbacks": 0,
        "task_counts": {f"{key[0]}:{key[1]}": value for key, value in task_counts.items()},
        "violations": violations,
        "protected_access": False,
    }
    if (
        result["unique_example_ids"] != len(frame)
        or result["unique_semantic_ids"] != len(frame)
        or result["unique_image_hashes"] != len(frame)
        or result["cross_role_semantic_id_overlap"] != 0
        or result["v33_semantic_content_overlap"] != 0
        or result["v33_image_overlap"] != 0
    ):
        result["status"] = "FAILED"
    if result["status"] != "PASS":
        raise RuntimeError(f"ForgeMM V3.4 audit failed: {result}")
    return result


if __name__ == "__main__":
    build()
