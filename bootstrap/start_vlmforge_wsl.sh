#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/c/Users/bjw-0/Downloads/vlm-forge"
HEAVY="$HOME/vlm-forge-heavy"

echo
echo "============================================================"
echo "VLM-FORGE WSL2 BOOTSTRAP"
echo "============================================================"
echo "Repo : $REPO"
echo "Heavy: $HEAVY"
echo

if [[ ! -d "$REPO/.git" ]]; then
    echo "ERROR: Git repo not found at $REPO" >&2
    exit 1
fi

if [[ ! -f "$REPO/VLMFORGE_CODEX_MASTER.md" ]]; then
    echo "ERROR: VLMFORGE_CODEX_MASTER.md missing." >&2
    exit 1
fi

# ------------------------------------------------------------
# A. Core Linux utilities
# ------------------------------------------------------------

missing=()

for cmd in bash curl git nvidia-smi; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        missing+=("$cmd")
    fi
done

if (( ${#missing[@]} > 0 )); then
    echo "Missing required commands: ${missing[*]}"
    echo "Installing required Ubuntu packages..."

    sudo apt-get update
    sudo apt-get install -y \
        curl \
        ca-certificates \
        git \
        build-essential \
        pkg-config
fi

# ------------------------------------------------------------
# B. WSL-native heavy storage
# ------------------------------------------------------------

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
    "$HEAVY/logs"

export VLMFORGE_HEAVY_ROOT="$HEAVY"

export HF_HOME="$HEAVY/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HEAVY/cache/huggingface/hub"
export TORCH_HOME="$HEAVY/cache/torch"
export UV_CACHE_DIR="$HEAVY/cache/uv"
export PIP_CACHE_DIR="$HEAVY/cache/pip"

export TMPDIR="$HEAVY/tmp"
export TMP="$HEAVY/tmp"
export TEMP="$HEAVY/tmp"

export PYTHONUTF8=1
export WANDB_MODE=offline
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

# Avoid CPU oversubscription while keeping preprocessing parallel.
CPU_COUNT="$(nproc)"
IO_WORKERS=$(( CPU_COUNT / 2 ))

if (( IO_WORKERS > 8 )); then
    IO_WORKERS=8
fi

if (( IO_WORKERS < 2 )); then
    IO_WORKERS=2
fi

export OMP_NUM_THREADS="$IO_WORKERS"
export MKL_NUM_THREADS="$IO_WORKERS"
export NUMEXPR_NUM_THREADS="$IO_WORKERS"

# ------------------------------------------------------------
# C. Show filesystem budget
# ------------------------------------------------------------

echo
echo "=== STORAGE ==="

df -h "$REPO"
df -h "$HEAVY"

# ------------------------------------------------------------
# D. Git compatibility for Windows-backed repo
# ------------------------------------------------------------

git -C "$REPO" config core.filemode false

if ! git -C "$REPO" status >/dev/null 2>&1; then
    if git -C "$REPO" status 2>&1 | grep -qi "dubious ownership"; then
        git config --global --add safe.directory "$REPO"
    fi
fi

git -C "$REPO" status --short || true

# ------------------------------------------------------------
# E. Install/update native Linux Codex
#
# Official OpenAI Linux standalone installer.
# ------------------------------------------------------------

export PATH="$HOME/.local/bin:$PATH"

NEED_CODEX=0

if ! command -v codex >/dev/null 2>&1; then
    NEED_CODEX=1
else
    CURRENT="$(codex --version 2>/dev/null || true)"
    echo "Existing WSL Codex: $CURRENT"
fi

if (( NEED_CODEX == 1 )); then
    echo
    echo "Installing native Linux Codex..."

    CODEX_NON_INTERACTIVE=true \
    curl -fsSL https://chatgpt.com/codex/install.sh | sh

    export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v codex >/dev/null 2>&1; then
    echo "ERROR: Linux Codex installation failed." >&2
    exit 1
fi

echo
echo "=== CODEX ==="
which codex
codex --version

# ------------------------------------------------------------
# F. Authentication
#
# Prefer existing WSL login.
# If absent, securely copy the already authenticated Windows
# ChatGPT Codex credential file without printing its contents.
# ------------------------------------------------------------

mkdir -p "$HOME/.codex"
chmod 700 "$HOME/.codex"

if ! codex login status >/dev/null 2>&1; then
    WINDOWS_AUTH="/mnt/c/Users/bjw-0/.codex/auth.json"

    if [[ -f "$WINDOWS_AUTH" ]]; then
        echo
        echo "Importing existing Windows Codex ChatGPT authentication into WSL..."

        install -m 600 \
            "$WINDOWS_AUTH" \
            "$HOME/.codex/auth.json"
    fi
fi

if ! codex login status; then
    echo
    echo "WSL Codex authentication is still required."
    echo "Launching codex login..."
    echo

    codex login
fi

if ! codex login status; then
    echo "ERROR: Codex authentication inside WSL is not working." >&2
    exit 1
fi

# ------------------------------------------------------------
# G. GPU qualification
# ------------------------------------------------------------

echo
echo "=== WSL GPU QUALIFICATION ==="

nvidia-smi \
    --query-gpu=index,name,memory.total,driver_version \
    --format=csv,noheader

# Python availability is useful but the research venv will
# be created by Codex later.
if command -v python3 >/dev/null 2>&1; then
    echo
    python3 --version
fi

# ------------------------------------------------------------
# H. Linux Codex sandbox smoke
# ------------------------------------------------------------

echo
echo "=== CODEX LINUX SANDBOX TEST ==="

SANDBOX_MODE="default"

set +e

DEFAULT_OUTPUT="$(
    cd "$REPO" &&
    codex \
        -c 'sandbox_mode="workspace-write"' \
        sandbox linux -- \
        /bin/bash -lc \
        'printf "CODEX_LINUX_SANDBOX_OK\n"; touch bootstrap/.wsl_sandbox_test; test -f bootstrap/.wsl_sandbox_test; rm bootstrap/.wsl_sandbox_test' \
        2>&1
)"

DEFAULT_CODE=$?

set -e

printf '%s\n' "$DEFAULT_OUTPUT" \
    > "$REPO/logs/wsl-sandbox-default.txt"

printf '%s\n' "$DEFAULT_OUTPUT"

if [[ $DEFAULT_CODE -ne 0 ]] ||
   ! grep -q "CODEX_LINUX_SANDBOX_OK" <<< "$DEFAULT_OUTPUT"; then

    echo
    echo "Default Linux sandbox failed."
    echo "Testing legacy Landlock fallback once..."

    set +e

    LEGACY_OUTPUT="$(
        cd "$REPO" &&
        codex \
            --enable use_legacy_landlock \
            -c 'sandbox_mode="workspace-write"' \
            sandbox linux -- \
            /bin/bash -lc \
            'printf "CODEX_LINUX_SANDBOX_OK\n"; touch bootstrap/.wsl_sandbox_test; test -f bootstrap/.wsl_sandbox_test; rm bootstrap/.wsl_sandbox_test' \
            2>&1
    )"

    LEGACY_CODE=$?

    set -e

    printf '%s\n' "$LEGACY_OUTPUT" \
        > "$REPO/logs/wsl-sandbox-legacy-landlock.txt"

    printf '%s\n' "$LEGACY_OUTPUT"

    if [[ $LEGACY_CODE -eq 0 ]] &&
       grep -q "CODEX_LINUX_SANDBOX_OK" <<< "$LEGACY_OUTPUT"; then

        SANDBOX_MODE="legacy-landlock"
        echo
        echo "Legacy Landlock sandbox: PASS"

    else
        echo
        echo "ERROR: Both Linux sandbox paths failed."
        echo
        echo "Inspect:"
        echo "  $REPO/logs/wsl-sandbox-default.txt"
        echo "  $REPO/logs/wsl-sandbox-legacy-landlock.txt"
        echo
        echo "Do NOT start the long Auto-review run."
        exit 1
    fi
else
    echo
    echo "Default Linux sandbox: PASS"
fi

# ------------------------------------------------------------
# I. Patch master specification for WSL-heavy storage
# ------------------------------------------------------------

if ! grep -q "WSL HEAVY STORAGE OVERRIDE" \
    "$REPO/VLMFORGE_CODEX_MASTER.md"; then

cat >> "$REPO/VLMFORGE_CODEX_MASTER.md" <<'EOF'

## WSL HEAVY STORAGE OVERRIDE

The authoritative Git repository remains:

/mnt/c/Users/bjw-0/Downloads/vlm-forge

The Windows C: volume had approximately 62 GB free during bootstrap.

Large ML assets MUST therefore use the WSL-native storage root supplied by:

VLMFORGE_HEAVY_ROOT

Expected default:

~/vlm-forge-heavy

Store large objects there, including:

- Hugging Face caches
- downloaded model snapshots
- raw datasets
- staged large datasets
- canonical large row-level datasets
- training checkpoints
- large temporary teacher/student logits
- heavyweight intermediate artifacts

Keep in the Windows Git repository:

- source code
- configs
- dataset/model registries
- licenses/manifests
- small fixtures
- aggregate evidence
- canonical summary tables
- figures
- technical reports
- claim ledgers
- release metadata

Do not duplicate large artifacts onto C: merely to fit an assumed repo-relative
layout.

The environment variable VLMFORGE_HEAVY_ROOT is authoritative for large local
storage.

Maintain at least 15 GiB free on the Windows C: volume.

Do not download optional 7B checkpoints or publication-scale datasets until
core experiments are complete and available disk capacity is re-qualified.

The WSL execution environment is the scientific compute environment.
Do not describe WSL GPU measurements as native-Windows measurements.
EOF

fi

# ------------------------------------------------------------
# J. Start prompt
# ------------------------------------------------------------

cat > "$REPO/START_PROMPT_WSL.txt" <<'EOF'
Read VLMFORGE_CODEX_MASTER.md in full and execute it as the authoritative
VLM-Forge 2.0 specification.

This session is running natively inside WSL2/Linux because the native Windows
Codex sandbox failed with CreateProcessAsUserW error 2.

The authoritative Git repository is:
  /mnt/c/Users/bjw-0/Downloads/vlm-forge

Heavy datasets, model caches, checkpoints, teacher logits, and large
intermediate artifacts must use VLMFORGE_HEAVY_ROOT, which is a writable
WSL-native filesystem directory supplied to this Codex session.

Before expensive work independently verify:

1. repo-local read/write,
2. VLMFORGE_HEAVY_ROOT read/write,
3. NVIDIA RTX GPU visibility,
4. Python environment,
5. PyTorch CUDA and BF16,
6. workspace network/download access,
7. disk capacity on both Windows repo volume and WSL-heavy volume.

Use CUDA for all heavy model training, inference, teacher scoring, KD, OPD,
reward-model training, and RL.

There is one physical RTX 4090 Laptop GPU. Do not launch independent competing
heavy GPU jobs. Maximize GPU parallelism inside each workload using batching,
BF16/QLoRA, gradient accumulation/checkpointing, pinned memory, prefetch,
DataLoader workers, dynamic padding/resolution bucketing, and batched
teacher/student operations.

Preserve negative results, experimental identities, and protected-data
boundaries.

Continue autonomously until one of the master specification's defined final
completion states is reached.
EOF

echo
echo "============================================================"
echo "WSL PREFLIGHT COMPLETE"
echo "============================================================"
echo "Repo        : $REPO"
echo "Heavy root  : $HEAVY"
echo "Codex       : $(codex --version)"
echo "Sandbox     : $SANDBOX_MODE"
echo "GPU         : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "============================================================"
echo

echo "The first project prompt is stored at:"
echo "  $REPO/START_PROMPT_WSL.txt"
echo

# ------------------------------------------------------------
# K. Launch interactive Codex with Auto-review
# ------------------------------------------------------------

CODEX_ARGS=(
    --approve-for-me
    -C "$REPO"
    --add-dir "$HEAVY"
    -m gpt-5.6-sol
    -c 'model_reasoning_effort="high"'
    -c 'web_search="live"'
    -c 'sandbox_workspace_write.network_access=true'
)

if [[ "$SANDBOX_MODE" == "legacy-landlock" ]]; then
    CODEX_ARGS+=(--enable use_legacy_landlock)
fi

echo
echo "Launching interactive Codex..."
echo
echo "After the TUI opens, paste the contents of START_PROMPT_WSL.txt"
echo "and press Enter."
echo

exec codex "${CODEX_ARGS[@]}"