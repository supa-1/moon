#!/usr/bin/env bash
set -eo pipefail
NAVI_RUN_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_RUN_ROOT/env.sh" runtime
exec ros2 launch navi_intent_ros course_navigation.launch.py \
  "params_file:=$NAVI_RUN_ROOT/src/navi_intent_ros/config/course_layout.yaml" "$@"
