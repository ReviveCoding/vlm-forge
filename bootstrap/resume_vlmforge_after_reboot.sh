#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/c/Users/bjw-0/Downloads/vlm-forge"
HEAVY="$HOME/vlm-forge-heavy"

export PATH="$HOME/.local/bin:$PATH"

# ============================================================
# Restore authoritative VLM-Forge runtime environment
# ============================================================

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
echo "VLM-FORGE REBOOT RECOVERY"
echo "============================================================"

# ------------------------------------------------------------
# Codex
# ------------------------------------------------------------

if ! command -v codex >/dev/null 2>&1; then
    echo "ERROR: WSL-native Codex is missing." >&2
    exit 1
fi

echo
echo "=== CODEX ==="
which codex
codex --version

if ! codex login status; then
    echo
    echo "Codex authentication needs to be restored."
    codex login --device-auth
fi

# ------------------------------------------------------------
# Repo
# ------------------------------------------------------------

if [[ ! -d "$REPO/.git" ]]; then
    echo "ERROR: Git repository missing: $REPO" >&2
    exit 1
fi

if [[ ! -f "$REPO/VLMFORGE_CODEX_MASTER.md" ]]; then
    echo "ERROR: VLMFORGE_CODEX_MASTER.md is missing." >&2
    exit 1
fi

echo
echo "=== GIT ==="
git -C "$REPO" status --short

# ------------------------------------------------------------
# Verify which master prompt is actually on disk
# ------------------------------------------------------------

echo
echo "=== MASTER PROMPT ==="

if grep -q "VLM-FORGE 3.1" "$REPO/VLMFORGE_CODEX_MASTER.md"; then
    echo "Master prompt: VLM-Forge 3.1 PASS"
else
    echo
    echo "============================================================"
    echo "MASTER PROMPT IS NOT V3.1"
    echo "============================================================"
    echo
    echo "Do NOT begin scientific execution with the older master."
    echo
    echo "Replace:"
    echo "  $REPO/VLMFORGE_CODEX_MASTER.md"
    echo
    echo "with the VLM-Forge 3.1 consolidated master prompt first."
    echo
    exit 3
fi

# ------------------------------------------------------------
# Host GPU
# ------------------------------------------------------------

echo
echo "=== HOST GPU ==="

nvidia-smi \
    --query-gpu=index,name,memory.total,driver_version \
    --format=csv,noheader

if ! nvidia-smi \
    --query-gpu=name \
    --format=csv,noheader |
    grep -q "RTX 4090"; then

    echo "ERROR: RTX 4090 is not visible inside WSL." >&2
    exit 1
fi

# ------------------------------------------------------------
# Storage
# ------------------------------------------------------------

echo
echo "=== STORAGE ==="
df -h "$REPO"
df -h "$HEAVY"

WIN_FREE_KB="$(df -Pk "$REPO" | awk 'NR==2 {print $4}')"
HEAVY_FREE_KB="$(df -Pk "$HEAVY" | awk 'NR==2 {print $4}')"

if (( WIN_FREE_KB < 15 * 1024 * 1024 )); then
    echo "ERROR: Windows C: volume is below the 15 GiB safety floor." >&2
    exit 1
fi

if (( HEAVY_FREE_KB < 100 * 1024 * 1024 )); then
    echo "ERROR: WSL heavy storage is below the 100 GiB safety floor." >&2
    exit 1
fi

# ------------------------------------------------------------
# GPU runner
# ------------------------------------------------------------

GPU_RUNNER="$REPO/bootstrap/vlmforge-gpu-run.sh"

if [[ ! -f "$GPU_RUNNER" ]]; then
    echo
    echo "GPU wrapper is missing. Recreating it."

cat > "$GPU_RUNNER" <<'GPU'
#!/usr/bin/env bash
set -uo pipefail

HEAVY="${VLMFORGE_HEAVY_ROOT:-$HOME/vlm-forge-heavy}"
LOCK="$HEAVY/.vlmforge-gpu-owner.lock"
LOG="$HEAVY/logs/gpu-owner.log"

mkdir -p "$HEAVY/logs"

if [[ ! -e /dev/dxg ]]; then
    echo "VLMFORGE_GPU_HOST_ACCESS_REQUIRED"
    exit 88
fi

exec 9>"$LOCK"

if ! flock -w 3600 9; then
    echo "Unable to acquire GPU ownership lock."
    exit 90
fi

START="$(date --iso-8601=seconds)"

{
    echo
    echo "GPU_JOB_START"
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

{
    echo "GPU_JOB_END"
    echo "time=$(date --iso-8601=seconds)"
    echo "exit_code=$STATUS"
    nvidia-smi \
        --query-gpu=name,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader || true
} >> "$LOG"

exit "$STATUS"
GPU

    chmod +x "$GPU_RUNNER"
else
    chmod +x "$GPU_RUNNER"
fi

echo
echo "GPU runner: PASS"

# ------------------------------------------------------------
# Inspect project execution/checkpoint state after reboot
# ------------------------------------------------------------

echo
echo "=== PROJECT STATE ==="

HAS_EXECUTION_STATE=0

if [[ -f "$REPO/artifacts/checkpoints/LATEST.json" ]]; then
    echo
    echo "Latest project checkpoint:"
    cat "$REPO/artifacts/checkpoints/LATEST.json"
    HAS_EXECUTION_STATE=1
fi

if [[ -f "$REPO/artifacts/controller/STATE.json" ]]; then
    echo
    echo "Controller state exists:"
    cat "$REPO/artifacts/controller/STATE.json"
    HAS_EXECUTION_STATE=1
fi

if [[ -f "$REPO/reports/CHECKPOINT_STATUS.md" ]]; then
    echo
    echo "Checkpoint status:"
    sed -n '1,100p' "$REPO/reports/CHECKPOINT_STATUS.md"
    HAS_EXECUTION_STATE=1
fi

# ------------------------------------------------------------
# Restart prompt
# ------------------------------------------------------------

cat > "$REPO/RESUME_AFTER_REBOOT.txt" <<'EOF'
Resume VLM-Forge 3.1 after an unexpected computer shutdown.

Read, in this order:

1. AGENTS.md if present
2. VLMFORGE_CODEX_MASTER.md
3. research/protocol.yaml if present
4. artifacts/controller/STATE.json if present
5. artifacts/checkpoints/LATEST.json if present
6. reports/CHECKPOINT_STATUS.md if present
7. relevant failure, command, resource, and training-checkpoint ledgers

Treat CP00 through CP09 as the authoritative execution spine.

Do not assume the interrupted phase completed.

For every phase that was RUNNING at shutdown:

- verify whether its process is gone,
- mark the interrupted attempt appropriately,
- inspect its artifact integrity,
- inspect CHECKPOINT_MANIFEST.json if present,
- resume from the latest complete valid training checkpoint when scientifically safe,
- otherwise restart only that phase from the last valid project checkpoint.

Do not rerun valid completed scientific phases.

Do not delete partial or negative artifacts.

Do not alter frozen scientific choices because of the interruption.

Use the WSL-native heavy root:
  ~/vlm-forge-heavy

Use the reviewed host GPU wrapper for CUDA-heavy work:
  bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh ...

Normal engineering and analysis remain sandboxed.

GPU-heavy commands require reviewed escalation through Auto-review.

Never silently fall back to CPU for model training, teacher/student inference,
KD, OPD, reward-model training, or RL.

There is one physical RTX 4090 Laptop GPU.

Continue automatically from the first incomplete valid checkpoint until CP09
or a genuine external blocker is reached.
EOF

if command -v clip.exe >/dev/null 2>&1; then
    cat "$REPO/RESUME_AFTER_REBOOT.txt" | clip.exe
fi

echo
echo "============================================================"
echo "RECOVERY PREFLIGHT: PASS"
echo "============================================================"
echo "Repo       : $REPO"
echo "Heavy root : $HEAVY"
echo "GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Codex      : $(codex --version)"
echo

# ------------------------------------------------------------
# Launch choice
# ------------------------------------------------------------

COMMON_ARGS=(
    --approve-for-me
    -C "$REPO"
    --add-dir "$HEAVY"
    -m gpt-5.6-sol
    -c 'model_reasoning_effort="high"'
    -c 'web_search="live"'
    -c 'sandbox_workspace_write.network_access=true'
    -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]"
    -c 'allow_login_shell=false'
)

if (( HAS_EXECUTION_STATE == 1 )); then
    echo "Existing VLM-Forge execution state detected."
    echo
    echo "Opening the Codex RESUME picker scoped to this repository."
    echo "Select the newest VLM-Forge session."
    echo
    echo "Then paste RESUME_AFTER_REBOOT.txt if the recovery instruction"
    echo "has not already been supplied."
    echo

    exec codex resume "${COMMON_ARGS[@]}"
else
    echo "No scientific controller/checkpoint state detected."
    echo
    echo "Launching a FRESH VLM-Forge 3.1 Codex session."
    echo "The start/recovery prompt has been copied to the clipboard."
    echo

    exec codex "${COMMON_ARGS[@]}"
fi