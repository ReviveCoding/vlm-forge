# Checkpoint recovery

Check the current branch, protocol identity, controller state, failure log and checkpoint manifest before selecting a recovery point. Keep run directories and checkpoint IDs separate across versions.

1. Confirm that a process marked `RUNNING` has actually stopped before marking the attempt `INTERRUPTED`. Preserve partial files and verify all available checksums.
2. Compare `LATEST.json` with the checkpoint manifest and the command and resource records. Resume from the most recent valid training checkpoint when the scientific configuration matches. Otherwise restart only the incomplete phase from its last valid project checkpoint.
3. Preserve completed phases, negative findings, protected outputs, model revisions and dataset permissions. Keep the original CP00 through CP09 sequence separate from V32-CP00 through V32-CP09.
4. For V3.2, verify the V3.1 archive and CP09 receipt first. Check `artifacts/v3.2/checkpoints/LATEST.json` and `reports/v3.2/CHECKPOINT_STATUS.md`. V32-CP01 requires `EVAL_CONTRACT_VALID` for MMLU and ARC before training. V32-CP04 requires `UTILITY_GATE_VALID` for gradient targets and one-step validation before a full M13 run.

The WSL workspace defaults to `$HOME/vlm-forge-heavy`. Use `bootstrap/vlmforge-gpu-run.sh` for approved CUDA workloads. Run one heavy GPU process at a time, record hardware and resource telemetry, and stop on failed GPU qualification. Keep smoke tests, pilots, development runs, shortlist comparisons and confirmation distinct.

## WSL workspace check

From a WSL checkout, run `bash bootstrap/start_vlmforge_wsl.sh`. It checks for 15 GiB free on the checkout filesystem and 100 GiB on the storage filesystem. Set `VLMFORGE_HEAVY_ROOT` to an absolute path outside the checkout to use another location.

- Add `--prepare` to create the cache, data, temporary, checkpoint and log directories after the checks pass.
- Add `--gpu` to inspect WSL device visibility. A visible device still requires the usual model and runtime qualification.
- The older launch and resume scripts now call this check. They leave login state, system packages, Git configuration and study files alone. Select the checkpoint separately before starting any workload.

## Historical replay

`bootstrap/vlmforge-v33-run.sh` runs Python from `$VLMFORGE_HEAVY_ROOT/venvs/vlmforge` and resolves the checkout from the script location. Unlike the workspace check, it executes the supplied Python arguments. Run approved GPU commands through the GPU wrapper.

The storage override selects the workspace. Archived code and manifests can still refer to absolute model, dataset and telemetry paths. Verify these against the original environment before replay. Stop if paths or checksums differ. The V3.3 supplement checks the archived V3.2 and V3.3 source trees against the release commit.

The [earlier bootstrap revision](https://github.com/ReviveCoding/vlm-forge/tree/9e19012497ad8bef072618d4bdc4f917062e4c91/bootstrap) and `bootstrap/final_execution_mode.txt` document the historical setup. Keep the recorded execution environment with its original study.
