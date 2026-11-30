#!/usr/bin/env bash
set -eo pipefail
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/navi_lidar_${UID}.lock"
flock -n 9 || { echo 'A managed Livox driver is already starting or running.' >&2; exit 2; }
NAVI_LIDAR_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_LIDAR_ROOT/env.sh" underlays
source "$NAVI_LIDAR_ROOT/sensor_workspaces.sh"
NAVI_LIVOX_SETUP="$(navi_sensor_setup_path ws_livox)"
[[ -f "$NAVI_LIVOX_SETUP" ]] || { echo "Build ws_livox first. Missing $NAVI_LIVOX_SETUP" >&2; exit 2; }
source "$NAVI_LIVOX_SETUP"
NAVI_LIVOX_PREFIX="$(ros2 pkg prefix livox_ros_driver2)"
echo "Livox package prefix: $NAVI_LIVOX_PREFIX"
if [[ -f "$NAVI_LIVOX_PREFIX/share/livox_ros_driver2/package.xml" ]]; then
  sha256sum "$NAVI_LIVOX_PREFIX/share/livox_ros_driver2/package.xml"
fi
if pgrep -af '(^|[[:space:]/])livox_ros_driver2_node([[:space:]]|$)'; then
  echo 'Livox driver already running. Use run_navigation.sh with existing sensor programs.' >&2
  exit 2
fi
exec ros2 launch livox_ros_driver2 msg_MID360_launch.py "$@"
