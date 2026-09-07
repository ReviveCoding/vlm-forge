#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/c/Users/bjw-0/Downloads/vlm-forge"
HEAVY="$HOME/vlm-forge-heavy"

export PATH="$HOME/.local/bin:$PATH"

export VLMFORGE_HEAVY_ROOT="$HEAVY"

export HF_HOME="$HEAVY/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HEAVY/cache/huggingface/hub"
export TORCH_HOME="$HEAVY/cache/torch"
export UV_CACHE_DIR="$HEAVY/cache/uv"
export PIP_CACHE_DIR="$HEAVY/cache/pip"

export TMPDIR="$HEAVY/tmp"
export TMP="$HEAVY/tmp"
export TEMP="$HEAVY/tmp"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

export PYTHONUTF8=1
export WANDB_MODE=offline
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

mkdir -p \
    "$HEAVY/cache/huggingface" \
    "$HEAVY/cache/torch" \
    "$HEAVY/cache/uv" \
    "$HEAVY/cache/pip" \
    "$HEAVY/tmp" \
    "$HEAVY/data/raw" \
    "$HEAVY/data/staged" \
    "$HEAVY/data/canonical" \
    "$HEAVY/checkpoints" \
    "$HEAVY/intermediate" \
    "$HEAVY/venvs" \
    "$HEAVY/logs" \
    "$REPO/bootstrap" \
    "$REPO/logs"

echo
echo "============================================================"
echo "VLM-FORGE FINAL WSL AUTO-REVIEW CONFIGURATION"
echo "============================================================"

# ------------------------------------------------------------
# 1. Basic qualification
# ------------------------------------------------------------

echo
echo "=== CODEX ==="
which codex
codex --version
codex login status

echo
echo "=== HOST GPU ==="

nvidia-smi \
    --query-gpu=index,name,memory.total,driver_version \
    --format=csv,noheader

echo
echo "=== STORAGE ==="

df -h "$REPO"
df -h "$HEAVY"

# Windows safety floor.
WIN_FREE_KB="$(df -Pk "$REPO" | awk 'NR==2 {print $4}')"

if (( WIN_FREE_KB < 15 * 1024 * 1024 )); then
    echo "ERROR: Windows volume has less than 15 GiB free." >&2
    exit 1
fi

# ------------------------------------------------------------
# 2. Confirm the default sandbox for NON-GPU work
#
# We already know GPU is blocked by bubblewrap on WSL2.
# That is NOT treated as a failure here.
# ------------------------------------------------------------

echo
echo "=== DEFAULT SANDBOX CONTROL-PLANE TEST ==="

set +e

SANDBOX_OUTPUT="$(
    cd "$REPO" &&
    codex \
        -c 'sandbox_mode="workspace-write"' \
        -c 'sandbox_workspace_write.network_access=true' \
        -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]" \
        sandbox -- \
        /bin/bash -lc "
            set -euo pipefail

            echo CONTROL_PROCESS_OK

            echo repo-ok \
                > '$REPO/bootstrap/.control_repo_test'
            grep -q repo-ok \
                '$REPO/bootstrap/.control_repo_test'
            rm \
                '$REPO/bootstrap/.control_repo_test'

            echo CONTROL_REPO_WRITE_OK

            echo heavy-ok \
                > '$HEAVY/.control_heavy_test'
            grep -q heavy-ok \
                '$HEAVY/.control_heavy_test'
            rm \
                '$HEAVY/.control_heavy_test'

            echo CONTROL_HEAVY_WRITE_OK

            curl -fsSI \
                --max-time 15 \
                https://huggingface.co \
                >/dev/null

            echo CONTROL_NETWORK_OK
        " \
        2>&1
)"

SANDBOX_CODE=$?

set -e

printf '%s\n' "$SANDBOX_OUTPUT" |
    tee "$REPO/logs/wsl-control-sandbox-final.txt"

if [[ $SANDBOX_CODE -ne 0 ]]; then
    echo "ERROR: Default control-plane sandbox failed." >&2
    exit 1
fi

for marker in \
    CONTROL_PROCESS_OK \
    CONTROL_REPO_WRITE_OK \
    CONTROL_HEAVY_WRITE_OK \
    CONTROL_NETWORK_OK
do
    if ! grep -q "$marker" <<< "$SANDBOX_OUTPUT"; then
        echo "ERROR: Missing sandbox marker: $marker" >&2
        exit 1
    fi
done

echo
echo "Default workspace-write control sandbox: PASS"

# ------------------------------------------------------------
# 3. GPU host-runner
#
# IMPORTANT:
# This script must be executed OUTSIDE the bubblewrap sandbox.
# Codex must request escalation, which Auto-review will review.
#
# It serializes all heavy GPU ownership.
# ------------------------------------------------------------

cat > "$REPO/bootstrap/vlmforge-gpu-run.sh" <<'GPU_RUNNER'
#!/usr/bin/env bash
set -uo pipefail

HEAVY="${VLMFORGE_HEAVY_ROOT:-$HOME/vlm-forge-heavy}"
LOCK="$HEAVY/.vlmforge-gpu-owner.lock"
LOG="$HEAVY/logs/gpu-owner.log"

mkdir -p "$HEAVY/logs"

# In WSL2 host execution, /dev/dxg must be visible.
# Bubblewrap currently hides this device.
if [[ ! -e /dev/dxg ]]; then
    echo "VLMFORGE_GPU_HOST_ACCESS_REQUIRED"
    echo "This GPU command must run via Codex sandbox escalation / Auto-review."
    exit 88
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi unavailable."
    exit 89
fi

exec 9>"$LOCK"

if ! flock -w 3600 9; then
    echo "Unable to acquire VLM-Forge GPU ownership lock."
    exit 90
fi

START="$(date --iso-8601=seconds)"

{
    echo
    echo "============================================================"
    echo "GPU JOB START"
    echo "time=$START"
    echo "pid=$$"
    printf 'command='
    printf '%q ' "$@"
    echo
    nvidia-smi \
        --query-gpu=name,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader || true
} >> "$LOG"

set +e

"$@"
STATUS=$?

set -e

END="$(date --iso-8601=seconds)"

{
    echo "GPU JOB END"
    echo "time=$END"
    echo "exit_code=$STATUS"
    nvidia-smi \
        --query-gpu=name,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader || true
    echo "============================================================"
} >> "$LOG"

exit "$STATUS"
GPU_RUNNER

chmod +x "$REPO/bootstrap/vlmforge-gpu-run.sh"

# ------------------------------------------------------------
# 4. Verify GPU runner OUTSIDE Codex sandbox
# ------------------------------------------------------------

echo
echo "=== HOST GPU RUNNER TEST ==="

bash "$REPO/bootstrap/vlmforge-gpu-run.sh" \
    nvidia-smi \
    --query-gpu=name,memory.total \
    --format=csv,noheader

echo "GPU host runner: PASS"

# ------------------------------------------------------------
# 5. Patch master prompt
# ------------------------------------------------------------

if ! grep -q "WSL GPU ESCALATION POLICY FINAL" \
    "$REPO/VLMFORGE_CODEX_MASTER.md"; then

cat >> "$REPO/VLMFORGE_CODEX_MASTER.md" <<'EOF'

## WSL GPU ESCALATION POLICY FINAL

The WSL2 scientific environment has a known Codex sandbox boundary:

- default workspace-write bubblewrap:
  process execution PASS
  repository write PASS
  VLMFORGE_HEAVY_ROOT write PASS
  network PASS
  GPU FAIL because WSL2 /dev/dxg is hidden by bubblewrap

- legacy Landlock:
  DO NOT ENABLE.
  It is incompatible with the active Codex permission profile requiring
  direct runtime enforcement.

Therefore use the following architecture.

### Normal operations

Keep all normal work inside the default Codex workspace-write sandbox:

- source editing
- code generation
- data manifests
- downloads
- preprocessing
- CPU EDA
- hashing
- DuckDB
- tests
- statistics
- figures
- reports
- CI-oriented checks

### GPU operations

Heavy GPU commands MUST be executed outside the bubblewrap sandbox via a
Codex permission escalation reviewed by Auto-review.

Do not first attempt known GPU workloads inside the sandbox.

Request elevated execution UP FRONT for commands requiring:

- nvidia-smi
- PyTorch CUDA model inference
- VLM training
- teacher inference
- student inference
- SFT
- KD
- OPD
- reward-model training
- GRPO / RL
- CUDA profiling
- GPU benchmarking

Use the standard wrapper:

bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh <command> <args...>

The wrapper:

- verifies WSL2 host GPU access,
- serializes GPU ownership with flock,
- logs job start/end,
- records GPU memory and temperature,
- returns the scientific command's true exit code.

The wrapper itself does not grant permission.
Codex must request sandbox escalation for the complete wrapper command.
Auto-review decides whether that boundary-crossing action may execute.

### Auto-review efficiency

GPU escalation is expected and is not an infrastructure failure.

Avoid generating a separate Auto-review request for every tiny GPU action.

Instead:

1. implement and validate as much code as possible inside the sandbox,
2. prepare one reproducible config or phase command,
3. request one GPU escalation for that meaningful phase,
4. let the GPU runner execute the entire bounded phase,
5. return to sandboxed analysis afterward.

Examples of good escalation granularity:

- one CUDA environment qualification,
- one SFT pilot,
- one OPD pilot,
- one frozen teacher-scoring phase,
- one confirmatory seed run,
- one GRPO phase.

Do not bundle unrelated destructive or system-administration operations into
GPU escalations.

### Circuit breaker

If Auto-review denies a GPU escalation:

- preserve the denial,
- do not bypass it,
- determine whether the command can be made narrower.

If the same valid GPU phase is denied twice:

mark that scientific phase BLOCKED_GPU_APPROVAL and report it.

Do not switch the entire Codex session to danger-full-access merely to obtain
GPU access.

### Scientific environment

Create the project Python environment under native Linux storage:

$HOME/vlm-forge-heavy/venvs/vlmforge

Heavy models, datasets, checkpoints, teacher logits, and intermediate results
remain under VLMFORGE_HEAVY_ROOT.

The authoritative Git repository remains:

/mnt/c/Users/bjw-0/Downloads/vlm-forge

All GPU measurements are WSL2/Linux host-level CUDA measurements executed
through reviewed escalation.
EOF

fi

# ------------------------------------------------------------
# 6. Create final Codex start prompt
# ------------------------------------------------------------

cat > "$REPO/START_PROMPT_WSL_AUTOREVIEW.txt" <<'EOF'
Read VLMFORGE_CODEX_MASTER.md in full and execute it as the authoritative
VLM-Forge 2.0 specification.

Environment qualification has established the following:

DEFAULT CODEX WORKSPACE-WRITE SANDBOX
- process execution: PASS
- repository write: PASS
- WSL-native heavy-root write: PASS
- outbound network: PASS
- GPU: intentionally unavailable because WSL2 /dev/dxg is hidden by the
  default bubblewrap sandbox

HOST WSL2 ENVIRONMENT
- NVIDIA GeForce RTX 4090 Laptop GPU: PASS
- heavy native-Linux storage: ~/vlm-forge-heavy
- authoritative repo: /mnt/c/Users/bjw-0/Downloads/vlm-forge

Keep ordinary engineering, downloads, preprocessing, analysis, tests,
statistics, and reporting sandboxed.

For GPU-requiring commands, do NOT first run the command inside bubblewrap.
Request sandbox escalation up front so Auto-review can review the exact
boundary-crossing action.

Execute approved GPU commands through:

bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh ...

The GPU wrapper serializes heavy GPU ownership and records telemetry.

Before the main research program:

1. create a workspace-local scientific environment under
   ~/vlm-forge-heavy/venvs/vlmforge,
2. install the minimal CUDA-compatible PyTorch/model stack required for the
   selected backend,
3. perform one reviewed escalated PyTorch CUDA/BF16 smoke test through the
   GPU runner,
4. confirm the tensor is actually on cuda:0,
5. confirm forward/backward/optimizer update,
6. record VRAM and environment evidence.

If that reviewed GPU qualification succeeds, proceed autonomously through the
entire feasible VLM-Forge research program.

Use only one independent heavy GPU owner at a time.

Maximize GPU utilization within each heavy workload using validated batching,
BF16/QLoRA, gradient accumulation/checkpointing, pinned memory, prefetch,
DataLoader workers, dynamic padding/resolution bucketing, and batched
teacher/student operations.

Use the smoke -> pilot -> development -> shortlist -> confirmatory funnel.

Do not download optional 7B models before the core research justifies them.

Preserve negative results, failures, experimental identities, license
boundaries, base-model exposure boundaries, and protected evaluation rules.

Do not disable the sandbox globally.

Do not use danger-full-access for the entire session.

Continue until one of the master specification's defined final scientific
states is reached.
EOF

# ------------------------------------------------------------
# 7. Copy prompt to Windows clipboard
# ------------------------------------------------------------

if command -v clip.exe >/dev/null 2>&1; then
    cat "$REPO/START_PROMPT_WSL_AUTOREVIEW.txt" | clip.exe
fi

# ------------------------------------------------------------
# 8. Record final preflight
# ------------------------------------------------------------

cat > "$REPO/bootstrap/final_execution_mode.txt" <<EOF
timestamp=$(date --iso-8601=seconds)
repo=$REPO
heavy_root=$HEAVY
codex=$(codex --version)
control_sandbox=workspace-write/bubblewrap
control_process=PASS
control_repo_write=PASS
control_heavy_write=PASS
control_network=PASS
control_gpu=EXPECTED_BLOCKED_WSL_DXG
gpu_execution=AUTOREVIEW_ESCALATION
gpu_wrapper=$REPO/bootstrap/vlmforge-gpu-run.sh
host_gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
EOF

echo
echo "============================================================"
echo "VLM-FORGE FINAL EXECUTION MODE: READY"
echo "============================================================"
echo
echo "Control sandbox : workspace-write / bubblewrap"
echo "Repo write      : PASS"
echo "Heavy write     : PASS"
echo "Network         : PASS"
echo "GPU in sandbox  : EXPECTED BLOCKED"
echo "Host GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "GPU execution   : Auto-review escalation"
echo "GPU runner      : $REPO/bootstrap/vlmforge-gpu-run.sh"
echo "Repo            : $REPO"
echo "Heavy root      : $HEAVY"
echo
echo "First prompt copied to Windows clipboard."
echo
echo "Launching interactive Codex..."
echo
echo "When Codex opens:"
echo "  Ctrl+V"
echo "  Enter"
echo
echo "============================================================"

# ------------------------------------------------------------
# 9. Launch final interactive Codex
#
# Keep normal sandbox + Auto-review.
# Do NOT enable legacy Landlock.
# Do NOT use danger-full-access.
# ------------------------------------------------------------

exec codex \
    --approve-for-me \
    -C "$REPO" \
    --add-dir "$HEAVY" \
    -m gpt-5.6-sol \
    -c 'model_reasoning_effort="high"' \
    -c 'web_search="live"' \
    -c 'sandbox_workspace_write.network_access=true' \
    -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]" \
    -c 'allow_login_shell=false'