#!/usr/bin/env bash
# Navigation guidance only. Start with base_link +X facing into the cave.
set -eo pipefail
NAVI_RETURN_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_RETURN_ROOT/env.sh" runtime
exec ros2 launch navi_intent_ros navigation.launch.py \
  "params_file:=$NAVI_RETURN_ROOT/src/navi_intent_ros/config/cave_return.yaml" "$@"
