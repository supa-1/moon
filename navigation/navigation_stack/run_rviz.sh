#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/navigation/env.sh" underlays
exec rviz2 -d "$ROOT/../fastlio_workspace_src/FAST_LIO_ROS2/rviz/fastlio.rviz" "$@"
