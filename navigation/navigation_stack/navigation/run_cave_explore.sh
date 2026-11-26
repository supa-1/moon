#!/usr/bin/env bash
# Guidance only: fixed half-turn, return to an unvisited branch, then explore.
set -eo pipefail
NAVI_EXPLORE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_EXPLORE_ROOT/env.sh" runtime
exec ros2 launch navi_intent_ros navigation.launch.py \
  "params_file:=$NAVI_EXPLORE_ROOT/src/navi_intent_ros/config/cave_explore.yaml" "$@"
