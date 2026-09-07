# Reproducibility

## Environment

Use WSL2 Ubuntu 22.04 and set `VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy`. The authoritative venv is `$VLMFORGE_HEAVY_ROOT/venvs/vlmforge`. Exact installed versions are recorded in `artifacts/environment/environment.json`; CUDA qualification is in `artifacts/environment/cuda_qualification.json`.

## Resume

Run `python -m vlmforge.controller run-all --resume`. It validates the latest checkpoint hashes and reports the first incomplete phase. Training run directories include `CHECKPOINT_MANIFEST.json`; protected raw outputs use fsynced partial JSONL files and atomic finalization.

## Identity and audits

Verify `artifacts/frozen/FREEZE_SHA256.txt`, each checkpoint `SHA256SUMS.txt`, source dataset hashes, raw-prediction digests, and the DuckDB/Parquet hashes recorded in `artifacts/analysis/confirmatory_statistics.json`. The v2 analysis repair is documented in `artifacts/evaluation/ANALYSIS_EVALUATOR_DEFECT_001.json`.

## GPU execution

All CUDA phases must be reviewed and invoked through `bootstrap/vlmforge-gpu-run.sh`. There is one physical `cuda:0`; do not enable CPU fallback or claim multi-GPU execution.

## Qualification

Run `ruff format --check .`, `ruff check .`, the scoped strict mypy command recorded in the qualification artifact, `pytest`, `python -m build`, and an isolated wheel-install smoke test. Large model reruns are intentionally separate from hosted CI.
