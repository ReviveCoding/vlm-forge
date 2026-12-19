#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash bootstrap/start_vlmforge_wsl.sh [--prepare] [--gpu]"
    echo "Inspect the checkout and storage. Use --prepare to create storage directories."
    echo "Use --gpu to check WSL device visibility. This script never starts a workload."
}

prepare=false
gpu=false
for option in "$@"; do
    case "$option" in
        --prepare) prepare=true ;;
        --gpu) gpu=true ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
if [[ ! -f "$repo/pyproject.toml" || ! -d "$repo/src/vlmforge" ]]; then
    echo "Missing VLM-Forge source tree in $repo" >&2
    exit 1
fi
heavy=$(realpath -m -- "${VLMFORGE_HEAVY_ROOT:-$HOME/vlm-forge-heavy}")
case "$heavy" in
    /|"$repo"|"$repo"/*)
        echo "Choose a separate storage directory outside the checkout." >&2
        exit 1
        ;;
esac

# Check the filesystem of the nearest existing ancestor before creating anything.
check_space() {
    local destination=$1 minimum_gib=$2 existing=$1 available
    while [[ ! -e "$existing" ]]; do
        existing=$(dirname -- "$existing")
    done
    if [[ ! -d "$existing" || ! -w "$existing" ]]; then
        echo "A writable directory is required at $existing" >&2
        return 1
    fi
    available=$(df -Pk -- "$existing" | awk 'NR==2 {print $4}')
    if [[ ! "$available" =~ ^[0-9]+$ ]] || (( available < minimum_gib * 1024 * 1024 )); then
        echo "Need at least $minimum_gib GiB free for $destination" >&2
        return 1
    fi
}

printf 'Checkout %s\nStorage %s\n' "$repo" "$heavy"
check_space "$repo" 15
check_space "$heavy" 100
if [[ "$gpu" == true ]]; then
    if [[ ! -e /dev/dxg ]] || ! command -v nvidia-smi >/dev/null; then
        echo "The WSL GPU device and nvidia-smi are required." >&2
        exit 1
    fi
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
fi
if [[ "$prepare" == true ]]; then
    mkdir -p -- "$heavy"/cache/{huggingface,torch,uv,pip} "$heavy"/data/{raw,staged,canonical} \
        "$heavy"/{tmp,checkpoints,intermediate,logs}
fi

echo "Storage checks passed. See docs/RECOVERY.md for checkpoint verification."
