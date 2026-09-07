from __future__ import annotations

import json
from pathlib import Path

import pytest

from vlmforge import assets, checkpoints, controller, ledger, paths


def _protocol_files(root: Path) -> None:
    (root / "research").mkdir(parents=True)
    (root / "research/protocol.yaml").write_text("project: test\n", encoding="utf-8")
    (root / "research/experiment_matrix.yaml").write_text("experiments: []\n", encoding="utf-8")


def test_paths_honor_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    heavy = tmp_path / "heavy"
    monkeypatch.setenv("VLMFORGE_REPO", str(repo))
    monkeypatch.setenv("VLMFORGE_HEAVY_ROOT", str(heavy))
    assert paths.repo_root() == repo.resolve()
    assert paths.heavy_root() == heavy


def test_asset_manifest_and_verification(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("alpha", encoding="utf-8")
    (source / "nested").mkdir()
    (source / "nested/b.txt").write_text("beta", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    result = assets.manifest(source, manifest_path)
    assert result["total_bytes"] == 9
    assert len(result["files"]) == 2
    assert assets.verify(manifest_path)["valid"]

    (source / "a.txt").write_text("changed", encoding="utf-8")
    failure = assets.verify(manifest_path)
    assert not failure["valid"]
    assert failure["errors"][0]["error"] == "size_mismatch"
    (source / "nested/b.txt").unlink()
    errors = assets.verify(manifest_path)["errors"]
    assert {item["error"] for item in errors} == {"size_mismatch", "missing"}
    with pytest.raises(FileNotFoundError):
        assets.manifest(tmp_path / "absent", tmp_path / "out.json")


def test_ledgers_record_commands_and_resources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    heavy = tmp_path / "heavy"
    repo.mkdir()
    heavy.mkdir()
    monkeypatch.setattr(ledger, "repo_root", lambda: repo)
    monkeypatch.setattr(ledger, "heavy_root", lambda: heavy)
    ledger.record_command("CP00", "test", "PASS", "evidence.json")
    command = json.loads(
        (repo / "artifacts/controller/COMMAND_LEDGER.jsonl").read_text(encoding="utf-8")
    )
    assert command["phase"] == "CP00"
    resource = ledger.record_resources("CP09")
    assert resource["windows_free_gib"] > 0
    assert resource["heavy_free_gib"] > 0


def test_checkpoint_create_validate_and_detect_tamper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    heavy = tmp_path / "heavy"
    repo.mkdir()
    heavy.mkdir()
    _protocol_files(repo)
    monkeypatch.setattr(checkpoints, "repo_root", lambda: repo)
    monkeypatch.setattr(checkpoints, "heavy_root", lambda: heavy)
    monkeypatch.setattr(checkpoints, "git_info", lambda: ("abc123", " M test\n"))
    protocol = checkpoints.protocol_identity()
    assert len(protocol["protocol_id"]) == 64
    target = checkpoints.create_checkpoint(
        "CP00_ENV_READY", "PASS", "qualified", ["environment"], "CP01", ["continue"]
    )
    assert target.name == "CP00_ENV_READY_attempt_01"
    assert checkpoints.validate_latest() == (True, [])
    second = checkpoints.create_checkpoint(
        "CP00_ENV_READY", "INVALID", "retry", [], "CP00", ["audit"]
    )
    assert second.name == "CP00_ENV_READY_attempt_02"
    (second / "summary.md").write_text("tampered", encoding="utf-8")
    valid, errors = checkpoints.validate_latest()
    assert not valid and errors == ["summary.md"]
    with pytest.raises(ValueError):
        checkpoints.create_checkpoint("CPX", "NOPE", "bad", [], None, [])


def test_validate_latest_without_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(checkpoints, "repo_root", lambda: tmp_path)
    assert checkpoints.validate_latest() == (False, ["No project checkpoint exists"])


def test_controller_initialize_advance_and_migrate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    current_identity = {"protocol_id": "p1", "files": "{}"}
    monkeypatch.setattr(controller, "repo_root", lambda: repo)
    monkeypatch.setattr(controller, "protocol_identity", lambda: current_identity)
    state = controller.ensure_controller()
    assert state["current_phase"] == "CP00"
    assert all(
        (repo / "artifacts/controller" / name).exists()
        for name in [
            "PHASE_LEDGER.jsonl",
            "FAILURE_LEDGER.jsonl",
            "COMMAND_LEDGER.jsonl",
            "RESOURCE_LEDGER.jsonl",
            "PROTOCOL_IDENTITY.json",
        ]
    )
    controller.mark_checkpoint_pass("CP00")
    advanced = json.loads((repo / "artifacts/controller/STATE.json").read_text())
    assert advanced["current_phase"] == "CP01"
    current_identity = {"protocol_id": "p2", "files": "{}"}
    old, new = controller.migrate_protocol("pre-freeze change")
    assert (old, new) == ("p1", "p2")
    migrated = json.loads((repo / "artifacts/controller/STATE.json").read_text())
    assert migrated["current_phase"] == "CP00"
    assert all(value["status"] == "PENDING" for value in migrated["phases"].values())


def test_controller_rejects_identity_change_and_postfreeze_migration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    directory = repo / "artifacts/controller"
    directory.mkdir(parents=True)
    state = {
        "protocol_id": "old",
        "phases": {cp: {"status": "PENDING", "name": name} for cp, name in controller.PHASES},
    }
    state["phases"]["CP05"]["status"] = "PASS"
    (directory / "STATE.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(controller, "repo_root", lambda: repo)
    monkeypatch.setattr(controller, "protocol_identity", lambda: {"protocol_id": "new"})
    with pytest.raises(RuntimeError, match="Protocol identity changed"):
        controller.ensure_controller()
    with pytest.raises(RuntimeError, match="forbidden after CP05"):
        controller.migrate_protocol("too late")


def test_controller_run_all_valid_and_invalid_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    (repo / "artifacts/checkpoints").mkdir(parents=True)
    (repo / "artifacts/checkpoints/LATEST.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(controller, "repo_root", lambda: repo)
    monkeypatch.setattr(controller, "ensure_controller", controller.initial_state)
    monkeypatch.setattr(controller, "protocol_identity", lambda: {"protocol_id": "p"})
    monkeypatch.setattr(controller, "validate_latest", lambda: (True, []))
    assert controller.run_all(True) == 0
    assert '"first_incomplete_phase": "CP00"' in capsys.readouterr().out
    monkeypatch.setattr(controller, "validate_latest", lambda: (False, ["bad"]))
    assert controller.run_all(True) == 2
    state = json.loads((repo / "artifacts/controller/STATE.json").read_text())
    assert state["status"] == "INVALID_CHECKPOINT_REQUIRES_AUDIT"
