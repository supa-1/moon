#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# One launch per Linux user, including copies in different directories.
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/navi_navigation_${UID}.lock"
flock -n 9 || { echo 'This user already has a managed navigation launch. Stop that terminal first.' >&2; exit 2; }
MODE=explore
for ARG in "$@"; do
  case "$ARG" in
    mode:=explore) MODE=explore ;;
    mode:=course) MODE=course ;;
    mode:=*) echo 'mode 只能是 explore 或 course' >&2; exit 2 ;;
    params_file:=*) echo '此入口使用与 dog_navi_1027 匹配的速度配置；自定义导航请使用 navigation/run_continuous.sh。' >&2; exit 2 ;;
    runtime_budget_file:=*) echo '请用 NAVI_RUNTIME_BUDGET_FILE=/绝对路径 同时设置启动等待和导航预算。' >&2; exit 2 ;;
  esac
done
PROFILE_FILE="${ROOT}/profiles/continuous_${MODE}.yaml"
RUNTIME_BUDGET_FILE="${NAVI_RUNTIME_BUDGET_FILE:-${ROOT}/profiles/runtime_budget.json}"
for REQUIRED_FILE in "$PROFILE_FILE" "$RUNTIME_BUDGET_FILE"; do
  [[ -f "$REQUIRED_FILE" ]] || { echo "Missing navigation input: $REQUIRED_FILE" >&2; exit 2; }
done
echo "Navigation profile: $PROFILE_FILE"
sha256sum "$PROFILE_FILE"
echo "Navigation runtime budget: $RUNTIME_BUDGET_FILE"
sha256sum "$RUNTIME_BUDGET_FILE"
unset REQUIRED_FILE
# Always start a new planner against a known, currently corrected localization
# session. The nodes also enforce the session protocol after this barrier.
bash "${ROOT}/wait_localization.sh" --timeout "${NAVI_STARTUP_TIMEOUT_S:-60}" --no-navigation
exec bash "${ROOT}/navigation/run_continuous.sh" "mode:=$MODE" \
  "params_file:=${PROFILE_FILE}" \
  "runtime_budget_file:=${RUNTIME_BUDGET_FILE}" "$@"
