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
JOB_STAMP="$(date +%Y%m%dT%H%M%S)"
TELEMETRY="$HEAVY/logs/gpu-telemetry-${JOB_STAMP}-$$.csv"
export VLMFORGE_GPU_TELEMETRY_PATH="$TELEMETRY"

echo "timestamp,index,utilization_gpu_percent,memory_used_mib,temperature_c,power_w" > "$TELEMETRY"
(
    while true; do
        NOW="$(date --iso-8601=seconds)"
        nvidia-smi \
            --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw \
            --format=csv,noheader,nounits 2>/dev/null | sed "s/^/$NOW,/" >> "$TELEMETRY" || true
        sleep 1
    done
) &
MONITOR_PID=$!

{
    echo
    echo "============================================================"
    echo "GPU JOB START"
    echo "time=$START"
    echo "pid=$$"
    printf 'command='
    printf '%q ' "$@"
    echo
    echo "telemetry=$TELEMETRY"
    nvidia-smi \
        --query-gpu=name,memory.used,memory.total,temperature.gpu \
        --format=csv,noheader || true
} >> "$LOG"

set +e

"$@"
STATUS=$?

set -e

kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true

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
