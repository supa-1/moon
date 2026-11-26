#!/usr/bin/env bash
set -eo pipefail
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/navi_stack_${UID}.lock"
flock -n 9 || { echo 'A managed sensor/navigation stack is already starting or running.' >&2; exit 2; }
NAVI_STACK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_STACK_ROOT/navigation/env.sh" runtime
exec /usr/bin/python3 "$NAVI_STACK_ROOT/navigation/tools/stack_runner.py" "$@"
