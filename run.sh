#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BPX_RUN_PYTHON="$(/usr/bin/python3 "$ROOT/run.py" interpreter)"
cd "$ROOT"
exec "$BPX_RUN_PYTHON" -u "$ROOT/run.py" "$@"
