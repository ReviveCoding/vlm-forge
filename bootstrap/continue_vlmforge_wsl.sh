#!/usr/bin/env bash
set -euo pipefail

REPO="/mnt/c/Users/bjw-0/Downloads/vlm-forge"
HEAVY="$HOME/vlm-forge-heavy"

export PATH="$HOME/.local/bin:$PATH"

echo
echo "============================================================"
echo "VLM-FORGE WSL CONTINUATION"
echo "============================================================"

# ------------------------------------------------------------
# 1. Verify installed Linux Codex
# ------------------------------------------------------------

if ! command -v codex >/dev/null 2>&1; then
    echo "ERROR: Linux Codex not found." >&2
    exit 1
fi

echo
echo "=== CODEX ==="
which codex
codex --version

# ------------------------------------------------------------
# 2. Prepare WSL-native heavy storage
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

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

export PYTHONUTF8=1
export WANDB_MODE=offline
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

CPU_COUNT="$(nproc)"
IO_WORKERS=$((CPU_COUNT / 2))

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
# 3. Storage qualification
# ------------------------------------------------------------

echo
echo "=== STORAGE ==="

df -h "$REPO"
df -h "$HEAVY"

WIN_AVAIL_KB="$(df -Pk "$REPO" | awk 'NR==2 {print $4}')"

if [[ -n "$WIN_AVAIL_KB" ]] &&
   (( WIN_AVAIL_KB < 15 * 1024 * 1024 )); then
    echo "ERROR: Windows C: volume has less than 15 GiB free." >&2
    exit 1
fi

touch "$HEAVY/.vlmforge_write_test"
rm "$HEAVY/.vlmforge_write_test"

# ------------------------------------------------------------
# 4. Git repo compatibility
# ------------------------------------------------------------

git -C "$REPO" config core.filemode false

if ! git -C "$REPO" status >/dev/null 2>&1; then
    if git -C "$REPO" status 2>&1 | grep -qi "dubious ownership"; then
        git config --global --add safe.directory "$REPO"
    fi
fi

echo
echo "=== GIT ==="
git -C "$REPO" status --short

# ------------------------------------------------------------
# 5. Authentication
# ------------------------------------------------------------

echo
echo "=== CODEX AUTH ==="

if ! codex login status >/dev/null 2>&1; then

    # Reuse the already authenticated Windows Codex token store
    # without printing its contents.
    WINDOWS_AUTH="/mnt/c/Users/bjw-0/.codex/auth.json"

    if [[ -f "$WINDOWS_AUTH" ]]; then
        mkdir -p "$HOME/.codex"
        chmod 700 "$HOME/.codex"

        echo "Importing existing Windows ChatGPT Codex authentication..."

        install -m 600 \
            "$WINDOWS_AUTH" \
            "$HOME/.codex/auth.json"
    fi
fi

if ! codex login status; then
    echo
    echo "Existing authentication could not be reused."
    echo "Starting official device authentication..."
    echo

    codex login --device-auth
fi

if ! codex login status; then
    echo "ERROR: WSL Codex authentication failed." >&2
    exit 1
fi

# ------------------------------------------------------------
# 6. NVIDIA / CUDA visibility
# ------------------------------------------------------------

echo
echo "=== NVIDIA GPU ==="

nvidia-smi \
    --query-gpu=index,name,memory.total,driver_version \
    --format=csv,noheader

if ! nvidia-smi \
    --query-gpu=name \
    --format=csv,noheader |
    grep -q "RTX 4090"; then

    echo "ERROR: Expected RTX 4090 GPU not visible inside WSL." >&2
    exit 1
fi

# ------------------------------------------------------------
# 7. Existing Python / PyTorch CUDA check
# ------------------------------------------------------------

echo
echo "=== PYTHON / PYTORCH PRECHECK ==="

if command -v python3 >/dev/null 2>&1; then
    python3 --version

    python3 - <<'PY' || true
try:
    import torch

    print("torch:", torch.__version__)
    print("cuda_available:", torch.cuda.is_available())
    print("cuda_devices:", torch.cuda.device_count())

    if torch.cuda.is_available():
        print("device0:", torch.cuda.get_device_name(0))
        print("bf16_supported:", torch.cuda.is_bf16_supported())

        x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        y = x @ x
        torch.cuda.synchronize()

        print("bf16_matmul:", tuple(y.shape))
except Exception as e:
    print("Existing PyTorch precheck unavailable:", repr(e))
PY
fi

# This is not yet a blocker if the system Python lacks torch.
# Codex will create the scientific environment.

# ------------------------------------------------------------
# 8. Bubblewrap presence
# ------------------------------------------------------------

echo
echo "=== LINUX SANDBOX DEPENDENCY ==="

if command -v bwrap >/dev/null 2>&1; then
    echo "bubblewrap: $(bwrap --version)"
else
    echo "bubblewrap is missing."
    echo "Installing Ubuntu bubblewrap package..."

    sudo apt-get update
    sudo apt-get install -y bubblewrap
fi

# WSL2 uses Codex's normal Linux bubblewrap sandbox path.
# Do not enable legacy Landlock unless the default path actually fails.

# ------------------------------------------------------------
# 9. Default Linux sandbox smoke
#
# Test BOTH:
#   Windows-backed repo
#   WSL-native heavy writable root
# ------------------------------------------------------------

echo
echo "=== CODEX WSL2 SANDBOX TEST ==="

set +e

SANDBOX_OUTPUT="$(
    cd "$REPO" &&
    codex \
        -c 'sandbox_mode="workspace-write"' \
        -c 'sandbox_workspace_write.network_access=true' \
        -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]" \
        sandbox linux -- \
        /bin/bash -lc \
        "
        set -e
        echo CODEX_LINUX_SANDBOX_START
        test \"\$(pwd)\" = \"$REPO\"
        echo repo-write > bootstrap/.codex_wsl_repo_test
        grep -q repo-write bootstrap/.codex_wsl_repo_test
        rm bootstrap/.codex_wsl_repo_test

        echo heavy-write > \"$HEAVY/.codex_wsl_heavy_test\"
        grep -q heavy-write \"$HEAVY/.codex_wsl_heavy_test\"
        rm \"$HEAVY/.codex_wsl_heavy_test\"

        echo CODEX_LINUX_SANDBOX_OK
        " \
        2>&1
)"

SANDBOX_CODE=$?

set -e

printf '%s\n' "$SANDBOX_OUTPUT" \
    > "$REPO/logs/wsl-sandbox-final.txt"

printf '%s\n' "$SANDBOX_OUTPUT"

if [[ $SANDBOX_CODE -ne 0 ]] ||
   ! grep -q "CODEX_LINUX_SANDBOX_OK" <<< "$SANDBOX_OUTPUT"; then

    echo
    echo "DEFAULT WSL2 CODEX SANDBOX FAILED."
    echo
    echo "Do not start the long Auto-review run yet."
    echo
    echo "Inspect:"
    echo "  $REPO/logs/wsl-sandbox-final.txt"
    exit 1
fi

echo
echo "Default WSL2 Linux sandbox: PASS"

# ------------------------------------------------------------
# 10. Network test through the same sandbox
# ------------------------------------------------------------

echo
echo "=== CODEX SANDBOX NETWORK TEST ==="

set +e

NET_OUTPUT="$(
    cd "$REPO" &&
    codex \
        -c 'sandbox_mode="workspace-write"' \
        -c 'sandbox_workspace_write.network_access=true' \
        -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]" \
        sandbox linux -- \
        /bin/bash -lc \
        'curl -fsSI --max-time 15 https://huggingface.co >/dev/null && echo CODEX_NETWORK_OK' \
        2>&1
)"

NET_CODE=$?

set -e

printf '%s\n' "$NET_OUTPUT" \
    > "$REPO/logs/wsl-network-final.txt"

printf '%s\n' "$NET_OUTPUT"

if [[ $NET_CODE -ne 0 ]] ||
   ! grep -q "CODEX_NETWORK_OK" <<< "$NET_OUTPUT"; then

    echo
    echo "ERROR: Codex sandbox network access failed."
    echo "Inspect:"
    echo "  $REPO/logs/wsl-network-final.txt"
    exit 1
fi

echo "Codex sandbox network: PASS"

# ------------------------------------------------------------
# 11. Persist WSL heavy-storage specification
# ------------------------------------------------------------

if ! grep -q "WSL HEAVY STORAGE OVERRIDE" \
    "$REPO/VLMFORGE_CODEX_MASTER.md"; then

cat >> "$REPO/VLMFORGE_CODEX_MASTER.md" <<'EOF'

## WSL HEAVY STORAGE OVERRIDE

The scientific compute environment is WSL2 Ubuntu.

The authoritative Git repository remains:

/mnt/c/Users/bjw-0/Downloads/vlm-forge

The large-data / model storage root is:

/home/bjw-0/vlm-forge-heavy

The environment variable VLMFORGE_HEAVY_ROOT points to this directory.

Store all heavy assets in VLMFORGE_HEAVY_ROOT, including:

- Hugging Face caches
- model snapshots
- raw/staged/canonical row-level datasets
- training checkpoints
- teacher logits
- rollout caches
- large intermediate artifacts
- heavyweight temporary files

The Windows-backed Git repository should contain primarily:

- source code
- configs
- small fixtures
- manifests
- aggregate evidence
- summary Parquet/CSV tables when compact
- figures
- technical reports
- cards
- claim ledgers
- release metadata

Do not duplicate large assets onto C:.

Maintain at least 15 GiB free on the Windows C: volume.

Do not download optional 7B models or publication-scale optional datasets
until core experiments are complete and storage is re-qualified.

All GPU performance numbers produced in this project are WSL2/Linux CUDA
measurements unless explicitly documented otherwise.
EOF

fi

# ------------------------------------------------------------
# 12. Start prompt
# ------------------------------------------------------------

cat > "$REPO/START_PROMPT_WSL.txt" <<'EOF'
Read VLMFORGE_CODEX_MASTER.md in full and execute it as the authoritative
VLM-Forge 2.0 specification.

This is the validated WSL2/Linux scientific compute session.

Authoritative source repository:
/mnt/c/Users/bjw-0/Downloads/vlm-forge

Heavy model/data/checkpoint storage:
/home/bjw-0/vlm-forge-heavy

Before expensive computation, independently verify the repository, writable
heavy root, current free disk space, Python scientific environment, PyTorch
CUDA/BF16 execution, model/backend licenses, and dataset licenses.

Use the NVIDIA RTX 4090 Laptop GPU for every compatible heavy model phase:
training, student inference, teacher inference, KD, OPD, reward-model
training, and RL.

Never silently replace a heavy GPU workload with CPU execution.

There is exactly one physical GPU. Run only one independent heavy GPU owner
at a time. Maximize parallel CUDA work inside that process using validated
batching, BF16/QLoRA, gradient accumulation/checkpointing, pinned memory,
prefetch, DataLoader workers, dynamic padding/resolution bucketing, and
batched teacher/student operations.

Use the staged smoke -> pilot -> development -> shortlist -> confirmatory
compute funnel. Do not download optional 7B models until core results justify
it.

Preserve negative results, failures, experimental identities, data-exposure
boundaries, licenses, and protected-evaluation rules.

Continue autonomously until one of the master specification's defined final
completion states is reached.
EOF

# ------------------------------------------------------------
# 13. Record WSL preflight evidence
# ------------------------------------------------------------

mkdir -p "$REPO/bootstrap"

cat > "$REPO/bootstrap/wsl_environment.txt" <<EOF
timestamp=$(date --iso-8601=seconds)
repo=$REPO
heavy_root=$HEAVY
codex=$(codex --version)
kernel=$(uname -r)
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
gpu_memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
sandbox=PASS
sandbox_network=PASS
EOF

# ------------------------------------------------------------
# 14. Final status
# ------------------------------------------------------------

echo
echo "============================================================"
echo "VLM-FORGE WSL PREFLIGHT: PASS"
echo "============================================================"
echo "Repo       : $REPO"
echo "Heavy root : $HEAVY"
echo "Codex      : $(codex --version)"
echo "Auth       : $(codex login status 2>&1 | tr '\n' ' ')"
echo "GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "Sandbox    : PASS"
echo "Network    : PASS"
echo
echo "Starting interactive Codex with Auto-review."
echo "When the TUI opens:"
echo
echo "  cat START_PROMPT_WSL.txt"
echo
echo "or paste that file's contents into the Codex prompt."
echo "============================================================"
echo

# ------------------------------------------------------------
# 15. Launch final interactive Codex
#
# Use both --add-dir and the explicit runtime writable_roots
# override so heavy WSL-native storage is writable.
# ------------------------------------------------------------

exec codex \
    --approve-for-me \
    -C "$REPO" \
    --add-dir "$HEAVY" \
    -m gpt-5.6-sol \
    -c 'model_reasoning_effort="high"' \
    -c 'web_search="live"' \
    -c 'sandbox_workspace_write.network_access=true' \
    -c "sandbox_workspace_write.writable_roots=[\"$HEAVY\"]"