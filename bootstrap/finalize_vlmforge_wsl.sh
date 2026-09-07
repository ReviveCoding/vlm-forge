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
    "$REPO/logs" \
    "$REPO/bootstrap"

echo
echo "============================================================"
echo "VLM-FORGE FINAL WSL SANDBOX QUALIFICATION"
echo "============================================================"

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

# ------------------------------------------------------------
# Current Codex build uses host-auto sandbox dispatch:
#
#   codex sandbox -- <command>
#
# Do not insert a literal "linux" after sandbox on this build.
# ------------------------------------------------------------

function run_sandbox_test() {
    local mode="$1"
    local logfile="$REPO/logs/wsl-sandbox-${mode}.txt"

    local extra=()

    if [[ "$mode" == "legacy-landlock" ]]; then
        extra+=(
            -c 'features.use_legacy_landlock=true'
        )
    fi

    echo
    echo "============================================================"
    echo "TESTING SANDBOX: $mode"
    echo "============================================================"

    set +e

    OUTPUT="$(
        cd "$REPO" &&
        codex \
            -c 'sandbox_mode="workspace-write"' \
            -c 'sandbox_workspace_write.network_access=true' \
            -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]" \
            "${extra[@]}" \
            sandbox -- \
            /bin/bash -lc "
                set -euo pipefail

                echo SANDBOX_PROCESS_OK

                printf 'repo-ok\n' \
                    > '$REPO/bootstrap/.sandbox_repo_test'
                grep -q repo-ok \
                    '$REPO/bootstrap/.sandbox_repo_test'
                rm \
                    '$REPO/bootstrap/.sandbox_repo_test'

                echo SANDBOX_REPO_WRITE_OK

                printf 'heavy-ok\n' \
                    > '$HEAVY/.sandbox_heavy_test'
                grep -q heavy-ok \
                    '$HEAVY/.sandbox_heavy_test'
                rm \
                    '$HEAVY/.sandbox_heavy_test'

                echo SANDBOX_HEAVY_WRITE_OK

                curl -fsSI \
                    --max-time 20 \
                    https://huggingface.co \
                    >/dev/null

                echo SANDBOX_NETWORK_OK

                nvidia-smi \
                    --query-gpu=name,memory.total,driver_version \
                    --format=csv,noheader

                echo SANDBOX_GPU_OK
            " \
            2>&1
    )"

    CODE=$?

    set -e

    printf '%s\n' "$OUTPUT" | tee "$logfile"

    if [[ $CODE -ne 0 ]]; then
        return 1
    fi

    for marker in \
        SANDBOX_PROCESS_OK \
        SANDBOX_REPO_WRITE_OK \
        SANDBOX_HEAVY_WRITE_OK \
        SANDBOX_NETWORK_OK \
        SANDBOX_GPU_OK
    do
        if ! grep -q "$marker" <<< "$OUTPUT"; then
            return 1
        fi
    done

    return 0
}

# ------------------------------------------------------------
# 1. Prefer default bubblewrap if it can also expose WSL GPU.
# ------------------------------------------------------------

SANDBOX_FLAVOR=""

if run_sandbox_test "default"; then
    SANDBOX_FLAVOR="default"
    echo
    echo "DEFAULT BUBBLEWRAP SANDBOX: FULL PASS"
else
    echo
    echo "Default sandbox did not pass all requirements."
    echo "Testing legacy Landlock fallback..."

    if run_sandbox_test "legacy-landlock"; then
        SANDBOX_FLAVOR="legacy-landlock"
        echo
        echo "LEGACY LANDLOCK SANDBOX: FULL PASS"
    fi
fi

# ------------------------------------------------------------
# 2. Stop safely if neither sandbox gives us GPU + writes + net.
# ------------------------------------------------------------

if [[ -z "$SANDBOX_FLAVOR" ]]; then
    echo
    echo "============================================================"
    echo "NO SAFE AUTO-REVIEW SANDBOX PASSED ALL VLM-FORGE REQUIREMENTS"
    echo "============================================================"
    echo
    echo "Do NOT launch the long Codex run yet."
    echo
    echo "Inspect:"
    echo "  $REPO/logs/wsl-sandbox-default.txt"
    echo "  $REPO/logs/wsl-sandbox-legacy-landlock.txt"
    echo
    echo "Host GPU itself is working, so the remaining issue is Codex sandbox"
    echo "device/permission exposure rather than CUDA or the NVIDIA driver."
    exit 2
fi

# ------------------------------------------------------------
# 3. Requalify disk floor.
# ------------------------------------------------------------

WIN_FREE_KB="$(df -Pk "$REPO" | awk 'NR==2 {print $4}')"
HEAVY_FREE_KB="$(df -Pk "$HEAVY" | awk 'NR==2 {print $4}')"

MIN_WIN_KB=$((15 * 1024 * 1024))
MIN_HEAVY_KB=$((100 * 1024 * 1024))

if (( WIN_FREE_KB < MIN_WIN_KB )); then
    echo "ERROR: Windows volume has less than 15 GiB free." >&2
    exit 1
fi

if (( HEAVY_FREE_KB < MIN_HEAVY_KB )); then
    echo "ERROR: WSL heavy root has less than 100 GiB free." >&2
    exit 1
fi

# ------------------------------------------------------------
# 4. Patch execution specification only once.
# ------------------------------------------------------------

if ! grep -q "FINAL WSL EXECUTION OVERRIDE" \
    "$REPO/VLMFORGE_CODEX_MASTER.md"; then

cat >> "$REPO/VLMFORGE_CODEX_MASTER.md" <<EOF

## FINAL WSL EXECUTION OVERRIDE

Validated scientific environment:

- Host: WSL2 Ubuntu 22.04
- GPU: NVIDIA GeForce RTX 4090 Laptop GPU, one physical GPU
- Authoritative Git repo:
  /mnt/c/Users/bjw-0/Downloads/vlm-forge
- Heavy native-Linux storage:
  $HEAVY
- Selected Codex Linux sandbox:
  $SANDBOX_FLAVOR

The system Python is not authoritative for the project.

Create the scientific Python environment under native WSL storage, preferably:

$HEAVY/venvs/vlmforge

Do not place the heavy scientific virtual environment under /mnt/c.

All compatible model training, inference, KD, OPD, teacher scoring,
reward-model training, and RL must use CUDA.

There is exactly one physical GPU.

Do not run independent heavy GPU jobs concurrently.

Use one heavy GPU owner at a time and parallelize inside that workload with
batching, BF16/QLoRA, gradient accumulation, gradient checkpointing, pinned
memory, prefetch, DataLoader workers, dynamic padding/resolution bucketing,
and batched teacher/student operations.

All heavy caches, datasets, checkpoints, rollout caches, teacher logits,
and large intermediate artifacts must remain under VLMFORGE_HEAVY_ROOT.

Maintain at least 15 GiB free on the Windows-backed repository volume.

Do not download optional 7B models until the core compute funnel justifies
them and storage is re-qualified.

The sandbox qualification tested all of:

- process execution
- Windows-backed repo write
- WSL-native heavy-root write
- outbound network
- NVIDIA GPU access

before the long Auto-review session was launched.
EOF

fi

# ------------------------------------------------------------
# 5. Create final first prompt.
# ------------------------------------------------------------

cat > "$REPO/START_PROMPT_WSL_FINAL.txt" <<EOF
Read VLMFORGE_CODEX_MASTER.md in full and execute it as the authoritative
VLM-Forge 2.0 specification.

The WSL2 execution path has been externally prequalified.

Validated environment:
- authoritative repo: $REPO
- heavy native-Linux storage: $HEAVY
- selected sandbox: $SANDBOX_FLAVOR
- physical GPU count: 1
- GPU: NVIDIA GeForce RTX 4090 Laptop GPU
- repo write: PASS
- heavy-root write: PASS
- sandbox network: PASS
- sandbox GPU access: PASS

The system Python does not currently provide PyTorch.

Create a reproducible scientific environment under:

$HEAVY/venvs/vlmforge

Do not install the ML stack globally.

Before downloading large data or models:
1. verify exact current model/dataset licenses,
2. estimate disk use,
3. preserve at least 15 GiB free on the Windows C: volume,
4. use VLMFORGE_HEAVY_ROOT for all large objects.

Use CUDA for every compatible heavy workload.

Never silently fall back to CPU for model training, teacher/student inference,
KD, OPD, reward-model training, or RL.

There is one physical GPU. Do not launch competing independent GPU-heavy jobs.
Maximize CUDA utilization within each workload instead.

Use the smoke -> pilot -> development -> shortlist -> confirmatory compute
funnel and continue autonomously until one of the defined final scientific
states is reached.

Preserve all negative results, failures, protocol identities, license
boundaries, base-model exposure boundaries, and protected-evaluation rules.
EOF

# Copy first prompt into the Windows clipboard from WSL.
if command -v clip.exe >/dev/null 2>&1; then
    cat "$REPO/START_PROMPT_WSL_FINAL.txt" | clip.exe
    echo
    echo "Final start prompt copied to Windows clipboard."
fi

# ------------------------------------------------------------
# 6. Record qualification.
# ------------------------------------------------------------

cat > "$REPO/bootstrap/wsl_final_qualification.txt" <<EOF
timestamp=$(date --iso-8601=seconds)
codex=$(codex --version)
repo=$REPO
heavy_root=$HEAVY
sandbox=$SANDBOX_FLAVOR
repo_write=PASS
heavy_write=PASS
network=PASS
gpu=PASS
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
gpu_memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
EOF

echo
echo "============================================================"
echo "VLM-FORGE WSL FINAL PREFLIGHT: PASS"
echo "============================================================"
echo "Repo       : $REPO"
echo "Heavy root : $HEAVY"
echo "Codex      : $(codex --version)"
echo "Sandbox    : $SANDBOX_FLAVOR"
echo "GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Network    : PASS"
echo "Repo write : PASS"
echo "Heavy write: PASS"
echo
echo "The final first prompt is:"
echo "  $REPO/START_PROMPT_WSL_FINAL.txt"
echo
echo "It has also been copied to the Windows clipboard if clip.exe was available."
echo "============================================================"
echo

# ------------------------------------------------------------
# 7. Build final interactive Codex invocation.
# ------------------------------------------------------------

CODEX_ARGS=(
    --approve-for-me
    -C "$REPO"
    --add-dir "$HEAVY"
    -m gpt-5.6-sol
    -c 'model_reasoning_effort="high"'
    -c 'web_search="live"'
    -c 'sandbox_workspace_write.network_access=true'
    -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]"
)

if [[ "$SANDBOX_FLAVOR" == "legacy-landlock" ]]; then
    CODEX_ARGS+=(
        -c 'features.use_legacy_landlock=true'
    )
fi

echo "Launching interactive Codex with Auto-review..."
echo
echo "When the TUI opens:"
echo "  Ctrl+V"
echo "  Enter"
echo

exec codex "${CODEX_ARGS[@]}"