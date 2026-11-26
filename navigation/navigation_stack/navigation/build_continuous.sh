#!/usr/bin/env bash
# Build the opt-in release and confirm its new adapter resolves to this copy.
set -eo pipefail
NAVI_CONTINUOUS_BUILD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$NAVI_CONTINUOUS_BUILD_ROOT/build.sh" "$@"
source "$NAVI_CONTINUOUS_BUILD_ROOT/env.sh" runtime
cd "$NAVI_CONTINUOUS_BUILD_ROOT"
/usr/bin/python3 - <<'PY'
import inspect
from pathlib import Path
from navi_intent_ros import continuous_exploration_node, debug_recorder_node
from navi_intent_core.exploration import continuous_mission, progress_archive

root = Path.cwd().resolve()
for module in (continuous_exploration_node, continuous_mission, progress_archive, debug_recorder_node):
    loaded = Path(inspect.getfile(module)).resolve()
    if not loaded.is_relative_to(root):
        raise SystemExit('Wrong continuous workspace: ' + str(loaded))
    print('Verified continuous module:', loaded)
PY
