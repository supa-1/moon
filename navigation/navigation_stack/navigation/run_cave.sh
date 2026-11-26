#!/usr/bin/env bash
# Start with base_link +X facing into the cave. This publishes intent only.
set -eo pipefail
NAVI_CAVE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_CAVE_ROOT/env.sh" runtime
exec ros2 launch navi_intent_ros navigation.launch.py \
  "params_file:=$NAVI_CAVE_ROOT/src/navi_intent_ros/config/cave_entry.yaml" "$@"
