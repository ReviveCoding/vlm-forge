#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/Users/bjw-0/Downloads/vlm-forge
export VLMFORGE_HEAVY_ROOT=/home/bjw-0/vlm-forge-heavy
export VLMFORGE_REPO=/mnt/c/Users/bjw-0/Downloads/vlm-forge
export PYTHONPATH="$VLMFORGE_REPO/src"
export HF_HOME="$VLMFORGE_HEAVY_ROOT/cache/huggingface"
export TORCH_HOME="$VLMFORGE_HEAVY_ROOT/cache/torch"
export TMPDIR="$VLMFORGE_HEAVY_ROOT/tmp"
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
exec "$VLMFORGE_HEAVY_ROOT/venvs/vlmforge/bin/python" -u "$@"
