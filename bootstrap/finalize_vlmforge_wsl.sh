#!/usr/bin/env bash
set -euo pipefail

# Preserve the old command name for existing runbooks.
echo "This command now checks the workspace only. See docs/RECOVERY.md to resume a run." >&2
exec bash "$(dirname -- "$0")/start_vlmforge_wsl.sh" "$@"
