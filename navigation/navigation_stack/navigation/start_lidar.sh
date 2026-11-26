#!/usr/bin/env bash
set -eo pipefail
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/navi_lidar_${UID}.lock"
flock -n 9 || { echo 'A managed Livox driver is already starting or running.' >&2; exit 2; }
NAVI_LIDAR_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_LIDAR_ROOT/env.sh" underlays
[[ -f "$HOME/ws_livox/install/local_setup.bash" ]] || { echo 'Build ws_livox first.' >&2; exit 2; }
source "$HOME/ws_livox/install/local_setup.bash"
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
