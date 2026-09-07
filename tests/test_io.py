from pathlib import Path

from vlmforge.io import append_jsonl, atomic_write_json, canonical_sha256, sha256_file


def test_atomic_json_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "state.json"
    atomic_write_json(path, {"b": 2, "a": 1})
    assert path.read_text(encoding="utf-8").endswith("\n")
    assert len(sha256_file(path)) == 64
    assert canonical_sha256({"a": 1}) == canonical_sha256({"a": 1})


def test_append_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    append_jsonl(path, {"event": "one"})
    append_jsonl(path, {"event": "two"})
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
