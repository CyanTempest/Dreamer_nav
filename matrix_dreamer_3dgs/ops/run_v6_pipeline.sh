#!/bin/bash
# v6 online training on the user-edited route with the v6 reward (two-tier lateral, roll), offline replay
# relabelled with the same referee; ONNX export and full-course evaluation on Colab L4.
# v6_prev_online_data (optional) holds episodes from an interrupted v6 run that is resumed from its checkpoint.
# Usage: BASE_CKPT=/content/m3dgs/runs/v4_online/latest.pkl ONLINE_S=3600 bash run_v6_pipeline.sh
set -euo pipefail

ROOT=/content/m3dgs
LOGS=$ROOT/logs
NAVPY=/content/navenv/bin/python
CKPT=$ROOT/runs/v6_online/latest.pkl
EVAL_OUT=$ROOT/eval_results_v6
SOCK=/tmp/m3dgs/dreamer.sock
BASE_CKPT=${BASE_CKPT:?set BASE_CKPT}
ONLINE_S=${ONLINE_S:-3600}
RELABEL=$ROOT/relabel_v6
mkdir -p "$LOGS" "$ROOT/verify"

mark() {
  echo "[$(date +%H:%M:%S)] $1" | tee -a "$LOGS/v6_pipeline.log"
}

srv_pid=""
stop_server() {
  if [[ -n "$srv_pid" ]]; then
    kill "$srv_pid" 2>/dev/null || true
    wait "$srv_pid" 2>/dev/null || true
  fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_server() {
  for ((i=0; i<180; i++)); do
    if ! kill -0 "$srv_pid" 2>/dev/null; then
      tail -n 40 "$1" >&2
      return 1
    fi
    if [[ -S "$SOCK" ]]; then return 0; fi
    sleep 2
  done
  mark "ERROR dreamer.sock timeout"
  return 1
}

mark "RELABEL_OFFLINE_REPLAY"
"$NAVPY" -u "$ROOT/ops/relabel_rewards.py" --route "$ROOT/data/route.npz" --ground "$ROOT/data/ground.npy" \
  --in-dirs "$ROOT/v2_online_data" "$ROOT/v4_online_data" "$ROOT/v5_online_data" "$ROOT/v6_prev_online_data" --out-root "$RELABEL" \
  2>&1 | tee "$LOGS/v6_relabel.log"

mark "WAIT_GS3D_SOCK"
for ((i=0; i<600; i++)); do
  if [[ -S /tmp/m3dgs/gs3d.sock ]]; then break; fi
  sleep 2
done
[[ -S /tmp/m3dgs/gs3d.sock ]] || { mark "ERROR gs3d.sock timeout"; exit 1; }

mark "V6_ONLINE_SERVER"
online_start=$(date +%s)
rm -f "$SOCK"
"$NAVPY" -u "$ROOT/src/dreamer_3dgs_server.py" \
  --mode online --size size12m --compute-dtype bfloat16 \
  --batch-size 16 --batch-length 48 --lr 2e-5 --train-ratio 128 \
  --online-frac 0.5 --min-online-steps 1500 --replay-capacity 60000 \
  --save-every-s 300 --online-duration-s "$ONLINE_S" \
  --load-ckpt "$BASE_CKPT" \
  --data-dirs "$RELABEL/v2_online_data" "$RELABEL/v4_online_data" "$RELABEL/v5_online_data" "$RELABEL/v6_prev_online_data" --logdir "$ROOT/runs/v6_online" \
  >"$LOGS/v6_online_server.log" 2>&1 &
srv_pid=$!
wait_server "$LOGS/v6_online_server.log"

mark "V6_ONLINE_POOL"
"$NAVPY" -u "$ROOT/ops/run_pool.py" \
  --workers 3 --driver dreamer --focus-prob 0.6 --yaw-jitter-deg 10 --dr --anti-stuck off \
  --max-steps 400 --duration-s $((ONLINE_S - 100)) --target-steps 0 --seed "${POOL_SEED:-7100}" \
  --out-dir "$ROOT/v6_online_data" --runs-dir "$ROOT/runs/v6_online_logs" \
  2>&1 | tee "$LOGS/v6_pool.log"

mark "WAIT_FINAL_CHECKPOINT"
for ((i=0; i<75; i++)); do
  if ! kill -0 "$srv_pid" 2>/dev/null; then break; fi
  sleep 2
done
if kill -0 "$srv_pid" 2>/dev/null; then
  mark "Online server timeout after 150s"
  stop_server
else
  wait "$srv_pid"
fi
srv_pid=""
if [[ ! -s "$CKPT" || $(stat -c %Y "$CKPT") -lt $online_start ]]; then
  mark "ERROR no checkpoint saved by this run"
  exit 1
fi
if ! grep -Fq 'Final checkpoint saved' "$LOGS/v6_online_server.log"; then
  mark "Using latest completed checkpoint from this run"
fi

mark "V6_EXPORT_ONNX"
python3 "$ROOT/src/export_dreamer_onnx.py" --ckpt "$CKPT" --out "$ROOT/verify/v6_online.onnx" \
  2>&1 | tee "$LOGS/v6_export.log" || mark "WARN ONNX export failed, continuing to eval"

mark "V6_EVAL_SERVER"
rm -f "$SOCK"
"$NAVPY" -u "$ROOT/src/dreamer_3dgs_server.py" \
  --mode eval --size size12m --compute-dtype bfloat16 --batch-size 2 --batch-length 16 \
  --load-ckpt "$CKPT" --logdir "$ROOT/runs/v6_eval_srv" \
  >"$LOGS/v6_eval_server.log" 2>&1 &
srv_pid=$!
wait_server "$LOGS/v6_eval_server.log"

eval_args=(--out-dir "$EVAL_OUT" --runs-dir "$ROOT/eval_runs_v6" --max-legs 60
           --max-steps-per-leg 1400 --budget-s 3300 --anti-stuck on)
for pass in 1 2 3; do
  mark "V6_EVAL_PASS_$pass"
  "$NAVPY" -u "$ROOT/ops/run_stage3_eval.py" "${eval_args[@]}" 2>&1 | tee "$LOGS/v6_eval_pass_$pass.log"
  if python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["finished"] else 1)' "$EVAL_OUT/summary.json"; then
    mark "ALL_V6_COMPLETE"
    exit 0
  fi
  if [[ $pass == 1 ]]; then eval_args+=(--resume); fi
done
mark "V6_EVAL_INCOMPLETE"
exit 1
