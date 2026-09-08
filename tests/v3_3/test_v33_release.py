from vlmforge.v33.control import ROOT
from vlmforge.v33.release import included


def test_release_rejects_weights_raw_rows_and_credentials_paths() -> None:
    for name in [
        "artifacts/v3.3/adapter.safetensors",
        "artifacts/v3.3/raw.parquet",
        "src/vlmforge/.env.local",
        "src/vlmforge/__pycache__/x.pyc",
        "artifacts/v3.3/release/LOCAL_RELEASE.json",
    ]:
        assert not included(ROOT / name)
    assert included(ROOT / "src/vlmforge/v33/utility.py")
    assert included(ROOT / "reports/v3.3/figures/reliability.png")
    assert not included(ROOT / "artifacts/v3.3/protected_example.png")
