#!/usr/bin/env bash
set -eo pipefail
NAVI_BUILD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_BUILD_ROOT/env.sh" underlays
[[ -f /usr/bin/colcon ]] || { echo 'Missing system colcon; install python3-colcon-common-extensions.' >&2; exit 2; }
cd "$NAVI_BUILD_ROOT"
/usr/bin/python3 /usr/bin/colcon build --base-paths src --symlink-install \
  --executor sequential --packages-select navi_intent_ros "$@"
source "$NAVI_BUILD_ROOT/env.sh" runtime
/usr/bin/python3 - <<'PY'
import inspect
from pathlib import Path
import navi_intent_core
from navi_intent_ros import exploration_node, intent_node

root = Path.cwd().resolve()
for module in (navi_intent_core, exploration_node, intent_node):
    loaded = Path(inspect.getfile(module)).resolve()
    if not loaded.is_relative_to(root):
        raise SystemExit('Wrong imported workspace: ' + str(loaded))
    print('Verified:', loaded)
PY
echo 'Build complete. No sensor or navigation node was started.'
