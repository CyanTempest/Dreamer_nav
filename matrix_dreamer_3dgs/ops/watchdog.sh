#!/usr/bin/env bash
export PATH=$HOME/.local/bin:$PATH
SESSION=${MV4_SESSION:-mx3dgs}
WALL_CAP=${M3DGS_WALL_CAP:-10800}
DELTA_CAP=${M3DGS_DELTA_CAP:-62}
LOG=$HOME/wang-sm/ATEC_NAV_WSM/research/matrix_dreamer_3dgs/logs/watchdog.log
bal() { colab usage 2>/dev/null | sed -n "s/Current balance: \([0-9.]*\).*/\1/p"; }
START=$(bal)
T0=$(date +%s)
echo "$(date -Is) watchdog start for [$SESSION], balance=$START, wall_cap=${WALL_CAP}s, delta_cap=${DELTA_CAP}CU" >> "$LOG"
SEEN=""
while true; do
  if colab sessions 2>/dev/null | grep -q "^\[$SESSION\]"; then
    [[ -z "$SEEN" ]] && SEEN=$(date +%s) && echo "$(date -Is) [$SESSION] active" >> "$LOG"
    NOW=$(date +%s); B=$(bal)
    if (( NOW - T0 >= WALL_CAP )) || { [[ -n "$B" && -n "$START" ]] && awk -v s="$START" -v b="$B" -v d="$DELTA_CAP" "BEGIN{exit !(s-b>=d)}"; }; then
      echo "$(date -Is) WATCHDOG LIMIT reached (elapsed=$((NOW-T0))s, balance=$B): stopping $SESSION" >> "$LOG"
      for i in 1 2 3; do timeout 120 colab stop -s "$SESSION" >> "$LOG" 2>&1; sleep 8; colab sessions 2>/dev/null | grep -q "^\[$SESSION\]" || break; done
      exit 0
    fi
  elif [[ -n "$SEEN" ]]; then
    echo "$(date -Is) [$SESSION] cleanly gone, balance=$(bal); watchdog exit" >> "$LOG"
    exit 0
  fi
  sleep 90
done
