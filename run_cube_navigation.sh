#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CUBE_NAV_PYTHON="$(/usr/bin/python3 -c 'import sys;sys.path.insert(0,sys.argv[1]);from cube_navigation_config import PYTHON;print(PYTHON)' "$ROOT")"
cd "$ROOT"
exec "$CUBE_NAV_PYTHON" -u "$ROOT/cube_navigation_entry.py" "$@"
