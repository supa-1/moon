#!/usr/bin/env bash
# Source after env.sh, which resets the ROS and library search paths.
NAVI_GENERATED_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)/.generated"
NAVI_SENSOR_WORKSPACE_ROOT="$NAVI_GENERATED_ROOT"
if [[ ! -f "$NAVI_GENERATED_ROOT/ws_livox/install/local_setup.bash" &&
      ! -f "$NAVI_GENERATED_ROOT/ws_fastlio/install/local_setup.bash" &&
      ( -f "$HOME/ws_livox/install/local_setup.bash" ||
        -f "$HOME/ws_fastlio/install/local_setup.bash" ) ]]; then
  NAVI_SENSOR_WORKSPACE_ROOT="$HOME"
fi

navi_sensor_setup_path() {
  printf '%s/%s/install/local_setup.bash\n' "$NAVI_SENSOR_WORKSPACE_ROOT" "$1"
}

NAVI_LIVOX_SDK_LIB="$NAVI_GENERATED_ROOT/livox_sdk2/install/lib"
if [[ "$NAVI_SENSOR_WORKSPACE_ROOT" == "$NAVI_GENERATED_ROOT" &&
      -f "$NAVI_LIVOX_SDK_LIB/liblivox_lidar_sdk_shared.so" ]]; then
  export LD_LIBRARY_PATH="$NAVI_LIVOX_SDK_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
