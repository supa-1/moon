#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CUBE_PYTHON="$(/usr/bin/python3 -c 'import sys;sys.path.insert(0,sys.argv[1]);from cube_vision_config import CONFIG;print(CONFIG["python"])' "$ROOT")"
cd "$ROOT"
exec "$CUBE_PYTHON" -u "$ROOT/cube_rgb_preview.py" "$@"
