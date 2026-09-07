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
export WANDB_MODE=offline
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUTF8=1

cd "$REPO"

echo
echo "============================================================"
echo "VLM-FORGE 3.2 SHUTDOWN RECOVERY"
echo "============================================================"

echo
echo "=== GIT ==="
git status --short --branch

echo
echo "=== LATEST PROJECT CHECKPOINT ==="
if [[ -f artifacts/v3.2/checkpoints/LATEST.json ]]; then
    cat artifacts/v3.2/checkpoints/LATEST.json
else
    echo "No LATEST.json found."
fi

echo
echo "=== CHECKPOINT STATUS ==="
if [[ -f reports/v3.2/CHECKPOINT_STATUS.md ]]; then
    sed -n '1,180p' reports/v3.2/CHECKPOINT_STATUS.md
fi

echo
echo "=== RECENT V3.2 RECOVERY MANIFESTS ==="
find "$HEAVY/v3.2" \
    -type f \
    -name CHECKPOINT_MANIFEST.json \
    -printf '%T@ %p\n' 2>/dev/null |
    sort -nr |
    head -12 |
    cut -d' ' -f2- || true

echo
echo "=== POSSIBLE PARTIAL UTILITY EVIDENCE ==="
find "$HEAVY/v3.2" \
    -type f \
    \( -iname '*utility*' -o -iname '*raw*' \) \
    -printf '%TY-%Tm-%Td %TH:%TM:%TS %s %p\n' 2>/dev/null |
    sort -r |
    head -20 || true

echo
echo "=== GPU ==="
nvidia-smi \
    --query-gpu=index,name,memory.total,memory.used,driver_version \
    --format=csv,noheader

echo
echo "=== STORAGE ==="
df -h "$REPO"
df -h "$HEAVY"

echo
echo "============================================================"
echo "Opening Codex resume picker."
echo "Choose the newest VLM-Forge 3.2 session."
echo "If cwd is requested, choose CURRENT directory:"
echo "  $REPO"
echo
echo "Then paste the recovery prompt with Ctrl+V and press Enter."
echo "============================================================"
echo

exec codex resume \
    --approve-for-me \
    -C "$REPO" \
    --add-dir "$HEAVY" \
    -m gpt-5.6-sol \
    -c 'model_reasoning_effort="high"' \
    -c 'web_search="live"' \
    -c 'sandbox_workspace_write.network_access=true' \
    -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]" \
    -c 'allow_login_shell=false' \
    -c 'resume_cwd="current"'