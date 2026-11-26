#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CUBE_WALK_PYTHON="$(/usr/bin/python3 -c 'import sys;sys.path.insert(0,sys.argv[1]);from cube_walk_config import PYTHON;print(PYTHON)' "$ROOT")"
cd "$ROOT"
exec "$CUBE_WALK_PYTHON" -u "$ROOT/cube_walk_entry.py" "$@"
