#!/usr/bin/env bash
# Source this file to select only ROS 2 and this standalone workspace.
if [[ -n "${CONDA_PREFIX:-}" || -n "${VIRTUAL_ENV:-}" ]]; then
  echo 'Deactivate conda/virtualenv before using the system ROS 2 Python.' >&2
  return 2 2>/dev/null || exit 2
fi
NAVI_INTENT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAVI_INTENT_ENV_MODE="${1:-runtime}"
if [[ "$NAVI_INTENT_ENV_MODE" != runtime && "$NAVI_INTENT_ENV_MODE" != underlays ]]; then
  echo 'Usage: source env.sh [runtime|underlays]' >&2
  return 2 2>/dev/null || exit 2
fi
if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo 'Missing ROS 2 Humble: /opt/ros/humble/setup.bash' >&2
  return 2 2>/dev/null || exit 2
fi
if [[ "$NAVI_INTENT_ENV_MODE" == runtime && ! -f "$NAVI_INTENT_ROOT/install/local_setup.bash" ]]; then
  echo "Build this workspace first: bash $NAVI_INTENT_ROOT/build.sh" >&2
  return 2 2>/dev/null || exit 2
fi
# Remove old overlays while preserving ROS_DOMAIN_ID, RMW and DDS settings.
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH PYTHONHOME
unset LD_LIBRARY_PATH ROS_PACKAGE_PATH PKG_CONFIG_PATH ROS_VERSION ROS_DISTRO ROS_PYTHON_VERSION
export PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/usr/local/sbin
export PYTHONNOUSERSITE=1
export COLCON_PYTHON_EXECUTABLE=/usr/bin/python3
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
source /opt/ros/humble/setup.bash || return $?
if [[ "$NAVI_INTENT_ENV_MODE" == runtime ]]; then
  source "$NAVI_INTENT_ROOT/install/local_setup.bash" || return $?
fi
if [[ "$(readlink -f "$(command -v python3)")" != "$(readlink -f /usr/bin/python3)" ]]; then
  echo 'ROS environment must resolve python3 to /usr/bin/python3.' >&2
  return 2 2>/dev/null || exit 2
fi
unset NAVI_INTENT_ENV_MODE
