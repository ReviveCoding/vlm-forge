# Reproducibility

Run from repository root with Python 3.10 and the project dependencies installed:

```bash
VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy python -m vlmforge.resume_evidence.cli run
```

The replay is CPU-only and reads tracked frozen JSON/CSV artifacts. Global seed: `34050001`.
Global bootstrap: 10,000 candidate resamples; key predictive classifiers: 20,000 stratified
candidate resamples. It verifies the frozen scientific tag/commit, frozen-path diff, CP04 PASS,
CP05 FAIL, terminal state, source counts, 12-cell blocks, and absence of protected access markers.

GitHub Actions runs portable unit/software checks only; it does not replay scientific models or
claim GPU retraining. Heavy raw data are not required for the portable resume-evidence tests.
