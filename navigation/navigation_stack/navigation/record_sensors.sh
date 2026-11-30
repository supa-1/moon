#!/usr/bin/env bash
# Optional raw replay evidence; never starts drivers or controls the robot.
set -eo pipefail
NAVI_RECORD_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_RECORD_ROOT/env.sh" underlays
source "$NAVI_RECORD_ROOT/sensor_workspaces.sh"
NAVI_LIVOX_SETUP="$(navi_sensor_setup_path ws_livox)"
if [[ -f "$NAVI_LIVOX_SETUP" ]]; then
  source "$NAVI_LIVOX_SETUP"
fi
NAVI_RECORD_PARENT="${NAVI_RECORD_DIRECTORY:-$HOME/.ros/navi_sensor_bags}"
mkdir -p "$NAVI_RECORD_PARENT"
NAVI_RECORD_TARGET="$NAVI_RECORD_PARENT/$(date +%Y%m%d_%H%M%S)_$$"
echo "Recording sensor and navigation topics to: $NAVI_RECORD_TARGET"
exec ros2 bag record --storage sqlite3 \
  --max-bag-duration 60 --max-bag-size 268435456 --max-cache-size 16777216 \
  --qos-profile-overrides-path "$NAVI_RECORD_ROOT/config/continuous_record_qos.yaml" \
  --output "$NAVI_RECORD_TARGET" \
  /livox/lidar /livox/imu /Odometry /tf /tf_static \
  /cloud_registered /cloud_registered_body /navi/scan \
  /navi/planner/map /navi/planner/status /navi/intent \
  /navi/planner/control_active /navi/planner/return_home "$@"

