#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="${VENV_DIR:-$root/../.clear-weighted-codec-venv}"
python_bin="${PYTHON_BIN:-python3}"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to install the locked environment." >&2
  exit 1
fi

if ! "$python_bin" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "Python 3.11 or later is required. Set PYTHON_BIN to a compatible interpreter." >&2
  exit 1
fi

UV_PROJECT_ENVIRONMENT="$venv" uv sync --frozen --extra paper --python "$python_bin"

"$venv/bin/clear-codec" verify --root "$root"
