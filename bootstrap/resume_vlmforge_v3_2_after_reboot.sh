#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/c/Users/bjw-0/Downloads/vlm-forge"
HEAVY="$HOME/vlm-forge-heavy"
V32_HEAVY="$HEAVY/v3.2"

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

export WANDB_MODE=offline
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUTF8=1

mkdir -p \
    "$HEAVY/tmp" \
    "$V32_HEAVY" \
    "$HEAVY/logs" \
    "$REPO/bootstrap" \
    "$REPO/logs"

echo
echo "============================================================"
echo "VLM-FORGE 3.2 REBOOT RECOVERY"
echo "============================================================"

# ------------------------------------------------------------
# 1. Codex
# ------------------------------------------------------------

echo
echo "=== CODEX ==="

if ! command -v codex >/dev/null 2>&1; then
    echo "ERROR: WSL Codex not found." >&2
    exit 1
fi

command -v codex
codex --version
codex login status

# ------------------------------------------------------------
# 2. Git / current branch
# ------------------------------------------------------------

echo
echo "=== GIT STATE ==="

cd "$REPO"

git status --short

echo
printf 'current_branch='
git branch --show-current || true

echo
echo "=== V3.1 ARCHIVAL STATUS ==="

if git rev-parse -q --verify "refs/tags/vlm-forge-v3.1.0" >/dev/null; then
    echo "V3.1 tag: PASS"
else
    echo "V3.1 tag: NOT YET CREATED"
fi

if git show-ref --verify --quiet "refs/heads/v3.2-followup"; then
    echo "V3.2 branch exists: PASS"
else
    echo "V3.2 branch exists: NO"
fi

# ------------------------------------------------------------
# 3. Master prompt
# ------------------------------------------------------------

echo
echo "=== V3.2 MASTER ==="

if [[ ! -f "$REPO/VLMFORGE_CODEX_MASTER_V3_2.md" ]]; then
    echo "ERROR: V3.2 master is missing." >&2
    exit 1
fi

grep -q "VLM-FORGE 3.2" "$REPO/VLMFORGE_CODEX_MASTER_V3_2.md"

echo "V3.2 master: PASS"

# ------------------------------------------------------------
# 4. GPU
# ------------------------------------------------------------

echo
echo "=== HOST GPU ==="

nvidia-smi \
    --query-gpu=index,name,memory.total,driver_version \
    --format=csv,noheader

if ! nvidia-smi --query-gpu=name --format=csv,noheader |
    grep -q "RTX 4090"; then

    echo "ERROR: RTX 4090 is not visible in WSL." >&2
    exit 1
fi

# ------------------------------------------------------------
# 5. Storage
# ------------------------------------------------------------

echo
echo "=== STORAGE ==="

df -h "$REPO"
df -h "$HEAVY"

WIN_FREE_KB="$(df -Pk "$REPO" | awk 'NR==2 {print $4}')"
HEAVY_FREE_KB="$(df -Pk "$HEAVY" | awk 'NR==2 {print $4}')"

if (( WIN_FREE_KB < 15 * 1024 * 1024 )); then
    echo "ERROR: Windows volume below 15 GiB safety floor." >&2
    exit 1
fi

if (( HEAVY_FREE_KB < 100 * 1024 * 1024 )); then
    echo "ERROR: WSL heavy storage below 100 GiB safety floor." >&2
    exit 1
fi

# ------------------------------------------------------------
# 6. Inspect V3.2 project checkpoint/controller state
# ------------------------------------------------------------

echo
echo "=== V3.2 PROJECT STATE ==="

FOUND_STATE=0

for f in \
    "$REPO/artifacts/v3.2/checkpoints/LATEST.json" \
    "$REPO/artifacts/v3.2/controller/STATE.json" \
    "$REPO/reports/v3.2/CHECKPOINT_STATUS.md"
do
    if [[ -f "$f" ]]; then
        echo
        echo "--- $f ---"
        sed -n '1,160p' "$f"
        FOUND_STATE=1
    fi
done

if (( FOUND_STATE == 0 )); then
    echo "No finalized V3.2 project checkpoint/controller state found yet."
    echo "The interrupted Codex session may still contain partial implementation."
fi

# ------------------------------------------------------------
# 7. Inspect recent recovery manifests in heavy root
# ------------------------------------------------------------

echo
echo "=== RECENT V3.2 TRAINING CHECKPOINT MANIFESTS ==="

if [[ -d "$V32_HEAVY" ]]; then
    find "$V32_HEAVY" \
        -type f \
        -name CHECKPOINT_MANIFEST.json \
        -printf '%T@ %p\n' 2>/dev/null |
        sort -nr |
        head -10 |
        cut -d' ' -f2- || true
fi

# IMPORTANT:
# Do NOT delete .vlmforge-gpu-owner.lock.
# flock ownership vanished with the dead process after reboot.
# The lock FILE may safely remain.

# ------------------------------------------------------------
# 8. Create reboot recovery instruction
# ------------------------------------------------------------

cat > "$REPO/RESUME_V3_2_AFTER_REBOOT.txt" <<'EOF'
Resume VLM-Forge 3.2 after an unexpected computer shutdown.

Read, in this order:

1. AGENTS.md
2. VLMFORGE_CODEX_MASTER_V3_2.md
3. research/v3.2 protocol and endpoint files if present
4. artifacts/v3.2 controller state if present
5. artifacts/v3.2/checkpoints/LATEST.json if present
6. reports/v3.2/CHECKPOINT_STATUS.md if present
7. V3.2 failure, command, resource, and checkpoint manifests
8. the current Git branch/status

First determine exactly where the interrupted V3.2 run stopped.

Do not assume the interrupted phase completed.

For any V3.2 phase left RUNNING when the computer shut down:

- verify the process is gone,
- classify that attempt as INTERRUPTED,
- preserve all partial artifacts,
- verify hashes/integrity where possible,
- inspect CHECKPOINT_MANIFEST.json,
- resume from the latest complete valid training checkpoint when scientifically safe,
- otherwise restart only that incomplete phase from the latest valid project checkpoint.

Do NOT rerun completed valid V3.2 phases.

Do NOT modify V3.1 historical evidence.

If V3.1 archival commit/tag or creation of branch `v3.2-followup` had not yet
completed before shutdown, resume that archival workflow first and audit the
staging set before committing.

Use:
  /home/bjw-0/vlm-forge-heavy

for heavy storage.

Use reviewed host-GPU execution via:
  bash /mnt/c/Users/bjw-0/Downloads/vlm-forge/bootstrap/vlmforge-gpu-run.sh ...

Never silently run heavy foundation-model work on CPU.

Continue automatically from the first incomplete valid V32-CP00 through
V32-CP09 checkpoint.

The first hard scientific gate remains:
V32-CP01 EVAL_CONTRACT_VALID.

Do not begin or resume new V3.2 model training unless the MMLU/ARC
multiple-choice evaluation contract has passed.

The next hard gate remains:
V32-CP04 UTILITY_GATE_VALID.

Do not full-run M13 until gradient-utility targets and one-step validation are
scientifically defensible.

Preserve negative results and all scientific boundaries.
EOF

if command -v clip.exe >/dev/null 2>&1; then
    cat "$REPO/RESUME_V3_2_AFTER_REBOOT.txt" | clip.exe
    echo
    echo "Recovery prompt copied to Windows clipboard."
fi

echo
echo "============================================================"
echo "RECOVERY PREFLIGHT: PASS"
echo "============================================================"
echo "Repo  : $REPO"
echo "Heavy : $HEAVY"
echo "GPU   : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo
echo "Opening Codex RESUME picker for this WSL repo."
echo
echo "Choose the newest VLM-Forge 3.2 session."
echo "After it opens, paste the recovery prompt:"
echo "  Ctrl+V"
echo "  Enter"
echo "============================================================"
echo

# ------------------------------------------------------------
# 9. Resume the previous interactive session
#
# Run from WSL, not native Windows.
# No --all, so picker remains cwd-scoped.
# ------------------------------------------------------------

exec codex resume \
    --approve-for-me \
    -C "$REPO" \
    --add-dir "$HEAVY" \
    -m gpt-5.6-sol \
    -c 'model_reasoning_effort="high"' \
    -c 'web_search="live"' \
    -c 'sandbox_workspace_write.network_access=true' \
    -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]" \
    -c 'allow_login_shell=false'