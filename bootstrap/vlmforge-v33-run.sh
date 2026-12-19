#!/usr/bin/env bash
set -euo pipefail
VLMFORGE_REPO=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
VLMFORGE_HEAVY_ROOT=$(realpath -m -- "${VLMFORGE_HEAVY_ROOT:-$HOME/vlm-forge-heavy}")
case "$VLMFORGE_HEAVY_ROOT" in
    /|"$VLMFORGE_REPO"|"$VLMFORGE_REPO"/*)
        echo "Choose a separate storage directory outside the checkout." >&2
        exit 1
        ;;
esac
export VLMFORGE_REPO VLMFORGE_HEAVY_ROOT
cd -- "$VLMFORGE_REPO"
export PYTHONPATH="$VLMFORGE_REPO/src"
export HF_HOME="$VLMFORGE_HEAVY_ROOT/cache/huggingface"
export TORCH_HOME="$VLMFORGE_HEAVY_ROOT/cache/torch"
export TMPDIR="$VLMFORGE_HEAVY_ROOT/tmp"
export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
exec "$VLMFORGE_HEAVY_ROOT/venvs/vlmforge/bin/python" -u "$@"
