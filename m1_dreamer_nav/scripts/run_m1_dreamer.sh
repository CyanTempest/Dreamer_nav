#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ZENOH_ENV="${M1_ZENOH_ENV:-$HOME/codex4nav/track_nav_ws/scripts/env.sh}"
if [[ -f "$ZENOH_ENV" ]]; then
  set +u
  source "$ZENOH_ENV"
  set -u
else
  set +u
  source /opt/ros/humble/setup.bash
  set -u
fi
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
exec /usr/bin/python3 -m m1_dreamer_nav.node --config "$ROOT/config/m1_dreamer_stair.yaml" "$@"
