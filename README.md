# VLM-Forge

[![CI](https://github.com/ReviveCoding/vlm-forge/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ReviveCoding/vlm-forge/actions/workflows/ci.yml)

VLM-Forge is reliability-first multimodal distillation research. It studies whether
task-local, multi-scale utility measurements remain valid within a training state and
transport across independently trained states. The current result is a scientifically valid
negative replication study—not a state-of-the-art result, production system, or efficacy
claim.

## V3.4 result

The frozen V3.4 protocol measured 3,072 candidate-state-eta interventions and 24,576
candidate-neighbor rows. Within-state task-local multi-scale validity passed, but the sealed
cross-state CP05 replication failed the frozen conjunction. Median cross-state Spearman was
0.289858 against a required minimum of 0.50, the minimum was 0.070604 against 0.20, and
regime-label agreement was 0.50 against 0.60.

Because CP05 failed, Oracle actionability, learned UC-OPD, long-horizon training,
confirmatory training, and protected/public evaluation were prohibited. VLM-Forge therefore
makes no Oracle or UC-OPD efficacy claim. These outcomes are unsupported, not measured
zeros.

Post-hoc analysis found substantial candidate × state interaction and lower reproducibility
for higher-resolution targets such as ranks and continuous magnitudes. Coarser sign decisions
were more reproducible. Those diagnostics explain the negative result within the study's
bounds; they do not establish a universal mechanism.

VLM-Forge is independent research and is not affiliated with, sponsored by, or endorsed by
Apple Inc. It does not reproduce Apple's per-token ideal-gradient method.

## Install and test

VLM-Forge requires Python 3.10 or newer. Python 3.10 is the primary CI-qualified
environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m compileall -q src
ruff format --check .
ruff check .
mypy --strict src/vlmforge/v34_analysis
pytest -m "not scientific_replay" --ignore=tests/v3_2/test_utility.py --ignore=tests/v3_4/test_v34_protocol.py
python -m build
python -c "import vlmforge; assert vlmforge.__version__ == '3.4.0'"
```

The `scientific_replay` tests validate immutable evidence held outside the repository. Run
them only in the qualified local evidence environment:

```bash
export VLMFORGE_HEAVY_ROOT="$HOME/vlm-forge-heavy"
pytest -m scientific_replay
```

Hosted CI validates portable software only. GitHub runners do not contain model caches,
adapters, logits, raw rows, or the frozen heavy evidence, and CI does not replay or retrain the
scientific experiment.

## Recovering an interrupted run

Use the [recovery guide](docs/RECOVERY.md) to identify a valid checkpoint, review the version-specific gates and preserve incomplete attempts.

## Reports and evidence

- [V3.4 technical report](reports/v3.4/VLM_FORGE_V3_4_TECHNICAL_REPORT.md)
- [V3.4 claim ledger](reports/v3.4/CLAIM_LEDGER.md)
- [V3.4 checkpoint status](reports/v3.4/CHECKPOINT_STATUS.md)
- [Advanced analysis report](reports/v3.4-analysis-supplement/ADVANCED_ANALYSIS_REPORT.md)
- [Advanced analysis claim boundary](reports/v3.4-analysis-supplement/CLAIM_BOUNDARY.md)
- [Advanced analysis reproducibility notes](reports/v3.4-analysis-supplement/REPRODUCIBILITY.md)

V3.1, V3.2, and V3.3 are closed historical studies. Their tagged protocols, reports, claim
ledgers, and scientific evidence remain immutable. Historical bootstrap and sandbox evidence
is intentionally preserved. The two ignored test modules import the optional ML/Torch stack
during collection; they remain part of local scientific qualification and are not silently
represented as hosted-CI coverage.

## Scope and licensing

Repository code is licensed under Apache-2.0. Dataset permissions and model-weight licenses
are separate records in `data/manifests/`; an `UNKNOWN` status is not permission to train,
evaluate, redistribute, or create derivatives. This repository does not publish model weights,
full logits, raw datasets, caches, credentials, or the external heavy-evidence store.
