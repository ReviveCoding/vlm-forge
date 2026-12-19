"""Exercise storage checks with a synthetic filesystem budget."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("bash"), reason="requires Linux and Bash"
)


def preflight(folder: Path, *options: str, free: int = 101) -> subprocess.CompletedProcess[str]:
    tools = folder / "tools"
    tools.mkdir(exist_ok=True)
    df = tools / "df"
    df.write_text(f"#!/bin/sh\necho header\necho disk 1 1 {free * 1024 * 1024} 0% /\n")
    df.chmod(0o700)
    return subprocess.run(
        ["bash", str(ROOT / "bootstrap/start_vlmforge_wsl.sh"), *options],
        cwd=folder,
        env={
            "HOME": str(folder),
            "PATH": f"{tools}:/usr/bin:/bin",
            "VLMFORGE_HEAVY_ROOT": str(folder / "study data"),
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_default_is_read_only(tmp_path: Path) -> None:
    result = preflight(tmp_path)
    assert result.returncode == 0, result.stderr
    assert {p.name for p in tmp_path.iterdir()} == {"tools"}


def test_storage_is_prepared_only_on_request(tmp_path: Path) -> None:
    result = preflight(tmp_path, "--prepare", free=100)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "study data" / "cache" / "torch").is_dir()
    assert (tmp_path / "study data" / "checkpoints").is_dir()


@pytest.mark.parametrize(("free", "limit"), [(14, 15), (99, 100)])
def test_low_space_stops_before_writes(tmp_path: Path, free: int, limit: int) -> None:
    result = preflight(tmp_path, "--prepare", free=free)
    assert result.returncode != 0
    assert f"{limit} GiB" in result.stderr
    assert not (tmp_path / "study data").exists()


def test_unknown_option_fails_closed(tmp_path: Path) -> None:
    assert preflight(tmp_path, "--prepare", "--unknown").returncode == 2
    assert not (tmp_path / "study data").exists()


@pytest.mark.parametrize("override", [False, True])
def test_v33_launcher_resolves_paths_and_preserves_arguments(
    tmp_path: Path, override: bool
) -> None:
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    heavy = tmp_path / ("study data" if override else "vlm-forge-heavy")
    if override:
        env["VLMFORGE_HEAVY_ROOT"] = str(heavy)
    interpreter = heavy / "venvs/vlmforge/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$PWD" "$VLMFORGE_REPO" "$VLMFORGE_HEAVY_ROOT" "$PYTHONPATH" "$@"\n'
    )
    interpreter.chmod(0o700)
    result = subprocess.run(
        ["bash", str(ROOT / "bootstrap/vlmforge-v33-run.sh"), "sample job.py", "--flag"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        str(ROOT),
        str(ROOT),
        str(heavy),
        str(ROOT / "src"),
        "-u",
        "sample job.py",
        "--flag",
    ]


def test_v33_launcher_rejects_storage_inside_checkout(tmp_path: Path) -> None:
    result = subprocess.run(
        ["bash", str(ROOT / "bootstrap/vlmforge-v33-run.sh"), "--version"],
        cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "VLMFORGE_HEAVY_ROOT": str(ROOT / "data")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "outside the checkout" in result.stderr
