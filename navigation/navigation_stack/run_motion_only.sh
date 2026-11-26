#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXECUTE=false
for ARG in "$@"; do
  case "$ARG" in --execute) EXECUTE=true ;; esac
done
echo "Motion wrapper: ${ROOT}/motion_only.py"
sha256sum "${ROOT}/motion_only.py" "${ROOT}/motion_feedback.py" \
  "${ROOT}/motion_logic.py" "${ROOT}/motion_relay.py"
if [[ "$EXECUTE" == true ]]; then
  [[ "${CONDA_DEFAULT_ENV:-}" == bpx ]] || {
    echo '运动模式请先执行 conda activate bpx；只观察无需 Conda。' >&2
    exit 2
  }
  exec python3 -B "${ROOT}/motion_only.py" "$@"
fi
exec /usr/bin/env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH -u LD_PRELOAD \
  /usr/bin/python3 -E -s -B "${ROOT}/motion_only.py" "$@"
