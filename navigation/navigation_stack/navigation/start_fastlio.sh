#!/usr/bin/env bash
set -eo pipefail
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/navi_fastlio_${UID}.lock"
flock -n 9 || { echo 'A managed FAST-LIO mapper is already starting or running.' >&2; exit 2; }
NAVI_FASTLIO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAVI_FASTLIO_ROOT/env.sh" underlays
source "$NAVI_FASTLIO_ROOT/sensor_workspaces.sh"
NAVI_LIVOX_SETUP="$(navi_sensor_setup_path ws_livox)"
NAVI_FASTLIO_SETUP="$(navi_sensor_setup_path ws_fastlio)"
for NAVI_SENSOR_ENV_FILE in "$NAVI_LIVOX_SETUP" "$NAVI_FASTLIO_SETUP"; do
  if [[ ! -f "$NAVI_SENSOR_ENV_FILE" ]]; then
    echo "Missing existing sensor installation: $NAVI_SENSOR_ENV_FILE" >&2
    exit 2
  fi
done
source "$NAVI_LIVOX_SETUP"
source "$NAVI_FASTLIO_SETUP"
unset NAVI_SENSOR_ENV_FILE
# The reviewed release uses fastlio_mapping; startup audits also recognize
# laser_mapping. Some builds name the executable fastlio_mapping_node.
if pgrep -af '(^|[[:space:]/])(fastlio_mapping(_node)?|laser_mapping)([[:space:]]|$)'; then
  echo 'FAST-LIO is already running; use that existing stream instead of launching a second mapper.' >&2
  exit 2
fi
if [[ -n "${NAVI_FASTLIO_CONFIG:-}" ]]; then
  NAVI_FASTLIO_SELECTED="$NAVI_FASTLIO_CONFIG"
elif [[ -f "$NAVI_FASTLIO_ROOT/config/fastlio_hallway.yaml" ]]; then
  NAVI_FASTLIO_SELECTED="$NAVI_FASTLIO_ROOT/config/fastlio_hallway.yaml"
elif [[ -f "$HOME/bpx_corridor/config/fastlio_hallway.yaml" ]]; then
  NAVI_FASTLIO_SELECTED="$HOME/bpx_corridor/config/fastlio_hallway.yaml"
else
  echo 'No previously working FAST-LIO configuration was found.' >&2
  echo "Copy your actual working YAML to: $NAVI_FASTLIO_ROOT/config/fastlio_hallway.yaml" >&2
  echo "Example: cp /absolute/path/to/your/working.yaml '$NAVI_FASTLIO_ROOT/config/fastlio_hallway.yaml'" >&2
  echo 'Or set NAVI_FASTLIO_CONFIG to its absolute path. The bundled example is not selected automatically.' >&2
  exit 2
fi
if [[ "$NAVI_FASTLIO_SELECTED" != /* || ! -f "$NAVI_FASTLIO_SELECTED" ]]; then
  echo "FAST-LIO configuration must be an existing absolute path: $NAVI_FASTLIO_SELECTED" >&2
  exit 2
fi
NAVI_FASTLIO_SELECTED="$(readlink -f "$NAVI_FASTLIO_SELECTED")"
NAVI_FASTLIO_VALIDATOR="$NAVI_FASTLIO_ROOT/tools/validate_fastlio_config.py"
if [[ ! -f "$NAVI_FASTLIO_VALIDATOR" ]]; then
  echo "Missing FAST-LIO configuration validator: $NAVI_FASTLIO_VALIDATOR" >&2
  exit 2
fi
/usr/bin/python3 "$NAVI_FASTLIO_VALIDATOR" "$NAVI_FASTLIO_SELECTED"
NAVI_FASTLIO_CONFIG_SHA256="$(sha256sum "$NAVI_FASTLIO_SELECTED" | awk '{print $1}')"
echo "Using existing FAST-LIO configuration: $NAVI_FASTLIO_SELECTED"
echo "FAST-LIO configuration SHA256: $NAVI_FASTLIO_CONFIG_SHA256"
exec ros2 launch fast_lio mapping.launch.py \
  "config_path:=$(dirname -- "$NAVI_FASTLIO_SELECTED")/" \
  "config_file:=$(basename -- "$NAVI_FASTLIO_SELECTED")" rviz:=false "$@"
