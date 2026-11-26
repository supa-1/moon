#!/usr/bin/env bash
set -eo pipefail
NAVI_RESET_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" != --new-mission ]]; then
  echo 'Usage: bash new_navigation_session.sh --new-mission'
  echo 'Ends the old map/branch/entrance session. The current position becomes the NEW entrance.'
  echo 'Stop the motion-controller process first. To continue an old cave mission, relocalization is required instead.'
  exit 2
fi
source "$NAVI_RESET_ROOT/navigation/env.sh" runtime
bash "$NAVI_RESET_ROOT/wait_localization.sh" --timeout 60
exec /usr/bin/python3 "$NAVI_RESET_ROOT/navigation/tools/reset_session.py"
