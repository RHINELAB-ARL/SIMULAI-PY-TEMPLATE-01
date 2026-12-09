#!/usr/bin/env bash
# Freeze exact installed package versions and capture hardware/Python metadata.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_FILE="${1:-${ROOT_DIR}/requirements.lock}"

python -m pip freeze --exclude-editable > "$OUT_FILE"
echo "Wrote lockfile to: $OUT_FILE"
