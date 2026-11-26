#!/usr/bin/env bash
set -eo pipefail
NAVI_WAIT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_WAIT_ROOT/navigation/env.sh" underlays
exec /usr/bin/python3 "$NAVI_WAIT_ROOT/navigation/tools/wait_localization.py" "$@"
