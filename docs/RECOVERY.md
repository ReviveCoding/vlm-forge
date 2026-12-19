# Checkpoint recovery

Check the current branch, protocol identity, controller state, failure log and checkpoint manifest before selecting a recovery point. Keep run directories and checkpoint IDs separate across versions.

1. Confirm that a process marked `RUNNING` has actually stopped before marking the attempt `INTERRUPTED`. Preserve partial files and verify all available checksums.
2. Compare `LATEST.json` with the checkpoint manifest and the command and resource records. Resume from the most recent valid training checkpoint when the scientific configuration matches. Otherwise restart only the incomplete phase from its last valid project checkpoint.
3. Preserve completed phases, negative findings, protected outputs, model revisions and dataset permissions. Keep the original CP00 through CP09 sequence separate from V32-CP00 through V32-CP09.
4. For V3.2, verify the V3.1 archive and CP09 receipt first. Check `artifacts/v3.2/checkpoints/LATEST.json` and `reports/v3.2/CHECKPOINT_STATUS.md`. V32-CP01 requires `EVAL_CONTRACT_VALID` for MMLU and ARC before training. V32-CP04 requires `UTILITY_GATE_VALID` for gradient targets and one-step validation before a full M13 run.

The WSL workspace defaults to `$HOME/vlm-forge-heavy`. Use `bootstrap/vlmforge-gpu-run.sh` for approved CUDA workloads. Run one heavy GPU process at a time, record hardware and resource telemetry, and stop on failed GPU qualification. Keep smoke tests, pilots, development runs, shortlist comparisons and confirmation distinct.
