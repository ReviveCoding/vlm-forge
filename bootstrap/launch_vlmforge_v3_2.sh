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

mkdir -p \
    "$HEAVY/cache/huggingface" \
    "$HEAVY/cache/torch" \
    "$HEAVY/cache/uv" \
    "$HEAVY/cache/pip" \
    "$HEAVY/tmp" \
    "$HEAVY/v3.2" \
    "$HEAVY/logs"

echo
echo "============================================================"
echo "VLM-FORGE 3.2 CODEX LAUNCH"
echo "============================================================"

echo
echo "=== CODEX ==="
command -v codex
codex --version
codex login status

echo
echo "=== REPO ==="
cd "$REPO"
git status --short

echo
echo "=== V3.1 ARCHIVE SOURCE ==="
test -f artifacts/checkpoints/CP09_RELEASE_DONE_attempt_01/checkpoint.json
echo "CP09: PASS"

echo
echo "=== V3.2 MASTER ==="
test -f VLMFORGE_CODEX_MASTER_V3_2.md
grep -q "VLM-FORGE 3.2" VLMFORGE_CODEX_MASTER_V3_2.md
echo "V3.2 master: PASS"

echo
echo "=== HOST GPU ==="
nvidia-smi \
    --query-gpu=index,name,memory.total,driver_version \
    --format=csv,noheader

echo
echo "=== STORAGE ==="
df -h "$REPO"
df -h "$HEAVY"

echo
echo "============================================================"
echo "READY"
echo "============================================================"
echo
echo "Codex will now open."
echo
echo "Paste VLMFORGE_V3_2_START_PROMPT.txt:"
echo "  Ctrl+V"
echo "  Enter"
echo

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