# Local CI qualification

- Evidence class: `MEASURED`
- Date: 2026-09-09
- Publication commit tested: `80f2c9b060f9979786666b961769774d7911a0a4`
- Clean checkout: detached Git worktree created from the publication commit
- Checkout path: heavy-root temporary storage (not part of the publication tree)
- Python: 3.10.12
- Environment: fresh virtual environment; `VLMFORGE_HEAVY_ROOT` unset; no model cache,
  adapters, logits, raw data, or prior build outputs supplied
- Scientific computation: none

## Commands and results

| Command | Result |
| --- | --- |
| `python -m pip install --upgrade pip build hatchling` | PASS |
| `python -m pip install -e ".[dev]"` | PASS |
| `python -m compileall -q src` | PASS |
| `ruff format --check .` | PASS; 197 files already formatted |
| `ruff check .` | PASS |
| `mypy --strict src/vlmforge/v34_analysis` | PASS; 8 files checked |
| `pytest -m "not scientific_replay" --ignore=tests/v3_2/test_utility.py --ignore=tests/v3_4/test_v34_protocol.py` | PASS; 73 passed, 5 deselected |
| `python -m build` | PASS; sdist and wheel built only in heavy-root temporary storage |
| `python -c "import vlmforge; assert vlmforge.__version__ == '3.4.0'"` | PASS |

The five deselected tests are explicitly marked `scientific_replay` and require immutable
evidence outside the repository. The two ignored modules import the optional ML/Torch stack
during test collection. They remain local scientific qualification coverage; hosted CI does
not install the GPU/ML stack and does not claim to replay the experiment.

This qualification tested portable software only. It did not run model inference, training,
distillation, protected/public evaluation, or post-hoc scientific analysis.
