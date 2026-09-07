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
echo "VLM-FORGE 3.2 RESUME"
echo "============================================================"

echo
echo "=== CURRENT STATE ==="

echo -n "branch="
git branch --show-current

echo
echo "latest checkpoint:"
cat artifacts/v3.2/checkpoints/LATEST.json

echo
echo "GPU:"
nvidia-smi \
    --query-gpu=name,memory.total \
    --format=csv,noheader

echo
echo "============================================================"
echo "Opening Codex resume picker."
echo
echo "Select the newest VLM-Forge 3.2 session."
echo "If Codex asks which cwd to use, choose:"
echo "  CURRENT DIRECTORY"
echo
echo "After the session opens:"
echo "  Ctrl+V"
echo "  Enter"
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