#!/bin/bash
# End-to-end v3 DreamerV3 (Original 42.6M 3DGS + MATRiX v1.1.2 M1 Official [Stair])
# Training + Full-Course Stage 3 Eval + 720p 3DGS Video Render + Stateful ONNX Export
# Tuned for Colab T4 (15 GB VRAM, 12.7 GB RAM, 2 vCPU, zero-RAM 3dgs_mmap, size12m).
set -euo pipefail

LOG="/content/m3dgs/logs/pipeline_v3.log"
STAGE="/content/m3dgs/logs/pipeline_stage.txt"
NAVPY="/content/navenv/bin/python"
mkdir -p /content/m3dgs/logs /content/m3dgs/v3_focus_seed /content/m3dgs/v3_online_data /content/m3dgs/eval_results_v3 /content/m3dgs/runs/v3_stage1 /content/m3dgs/runs/v3_stage2_online /content/m3dgs/verify

mark() {
  echo "[$(date +%H:%M:%S)] $1" | tee "$STAGE"
}

mark "WAIT_GS3D_SOCK"
for i in $(seq 1 600); do
  if [ -S /tmp/m3dgs/gs3d.sock ]; then break; fi
  sleep 2
done
[ -S /tmp/m3dgs/gs3d.sock ] || { echo "ERROR: /tmp/m3dgs/gs3d.sock not ready"; exit 1; }
echo "=== GS3D READY ==="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
free -h

# ---------------- STEP 2a: TARGETED 6-ZONE FAILURE-RECOVERY SEED ----------------
mark "STEP2A_FOCUS_SEED"
"$NAVPY" -u /content/m3dgs/ops/run_pool.py \
  --workers 1 \
  --driver expert_mix \
  --focus-prob 0.85 \
  --yaw-jitter-deg 18 \
  --dr \
  --max-steps 300 \
  --duration-s 1200 \
  --target-steps 2400 \
  --seed 3100 \
  --out-dir /content/m3dgs/v3_focus_seed \
  --runs-dir /content/m3dgs/runs/v3_focus_seed_logs \
  | tee /content/m3dgs/logs/step2a_focus_seed.log

echo "=== STEP 2a DONE: $(ls /content/m3dgs/v3_focus_seed/*.npz 2>/dev/null | wc -l) eps ==="

# ---------------- STEP 2b: V3 STAGE 1 WARM-START REFRESH ----------------
mark "STEP2B_STAGE1_PRETRAIN"
"$NAVPY" -u /content/m3dgs/src/dreamer_3dgs_server.py \
  --mode pretrain \
  --size size12m \
  --compute-dtype bfloat16 \
  --batch-size 12 \
  --batch-length 64 \
  --updates 1200 \
  --replay-capacity 35000 \
  --save-every-s 180 \
  --load-ckpt /content/m3dgs/runs/v2_stage2_online/latest.pkl \
  --data-dirs /content/m3dgs/v3_focus_seed /content/m3dgs/v2_online_data \
  --logdir /content/m3dgs/runs/v3_stage1 \
  | tee /content/m3dgs/logs/step2b_stage1.log

ls -lh /content/m3dgs/runs/v3_stage1/latest.pkl

# ---------------- STEP 2c: V3 STAGE 2 LIVE ONLINE RL ----------------
mark "STEP2C_STAGE2_ONLINE"
rm -f /tmp/m3dgs/dreamer.sock
"$NAVPY" -u /content/m3dgs/src/dreamer_3dgs_server.py \
  --mode online \
  --size size12m \
  --compute-dtype bfloat16 \
  --batch-size 8 \
  --batch-length 64 \
  --train-ratio 64 \
  --online-frac 0.25 \
  --min-online-steps 400 \
  --replay-capacity 30000 \
  --save-every-s 240 \
  --online-duration-s 2500 \
  --load-ckpt /content/m3dgs/runs/v3_stage1/latest.pkl \
  --data-dirs /content/m3dgs/v3_focus_seed /content/m3dgs/v2_online_data \
  --logdir /content/m3dgs/runs/v3_stage2_online \
  >/content/m3dgs/logs/step2c_dreamer_online.log 2>&1 &
SRV_PID=$!

for i in $(seq 1 180); do
  if [ -S /tmp/m3dgs/dreamer.sock ]; then break; fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: dreamer online server died early:"
    tail -n 40 /content/m3dgs/logs/step2c_dreamer_online.log
    exit 1
  fi
  sleep 2
done
[ -S /tmp/m3dgs/dreamer.sock ] || { echo "ERROR: dreamer.sock timeout"; exit 1; }
echo "=== DREAMER ONLINE SERVER READY (pid=$SRV_PID) ==="

"$NAVPY" -u /content/m3dgs/ops/run_pool.py \
  --workers 1 \
  --driver dreamer \
  --focus-prob 0.65 \
  --yaw-jitter-deg 18 \
  --dr \
  --max-steps 360 \
  --duration-s 2400 \
  --target-steps 6000 \
  --seed 3500 \
  --out-dir /content/m3dgs/v3_online_data \
  --runs-dir /content/m3dgs/runs/v3_online_logs \
  | tee /content/m3dgs/logs/step2c_pool.log

# Wait cleanly for online server to save final checkpoint (up to 150s)
for i in $(seq 1 75); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
  sleep 2
done
kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true
ls -lh /content/m3dgs/runs/v3_stage2_online/latest.pkl

# ---------------- STEP 3: STAGE 3 FULL-COURSE DETERMINISTIC EVAL ----------------
mark "STEP3_FULL_EVAL"
rm -f /tmp/m3dgs/dreamer.sock
"$NAVPY" -u /content/m3dgs/src/dreamer_3dgs_server.py \
  --mode eval \
  --size size12m \
  --compute-dtype bfloat16 \
  --batch-size 2 \
  --batch-length 16 \
  --load-ckpt /content/m3dgs/runs/v3_stage2_online/latest.pkl \
  --logdir /content/m3dgs/runs/v3_eval_srv \
  >/content/m3dgs/logs/step3_dreamer_eval.log 2>&1 &
EVAL_PID=$!

for i in $(seq 1 120); do
  if [ -S /tmp/m3dgs/dreamer.sock ]; then break; fi
  if ! kill -0 "$EVAL_PID" 2>/dev/null; then
    echo "ERROR: dreamer eval server died early:"
    tail -n 40 /content/m3dgs/logs/step3_dreamer_eval.log
    exit 1
  fi
  sleep 2
done
[ -S /tmp/m3dgs/dreamer.sock ] || { echo "ERROR: eval dreamer.sock timeout"; exit 1; }

"$NAVPY" -u /content/m3dgs/ops/run_stage3_eval.py \
  --out-dir /content/m3dgs/eval_results_v3 \
  --runs-dir /content/m3dgs/eval_runs_v3 \
  --max-legs 60 \
  --max-steps-per-leg 1400 \
  --budget-s 3300 \
  | tee /content/m3dgs/logs/step3_eval.log

# Auto-resume once if not yet finished
if python3 -c 'import json; d=json.load(open("/content/m3dgs/eval_results_v3/summary.json")); exit(0 if d.get("finished") else 1)'; then
  echo "=== STAGE 3 FINISHED IN FIRST PASS ==="
else
  mark "STEP3_FULL_EVAL_RESUME"
  "$NAVPY" -u /content/m3dgs/ops/run_stage3_eval.py \
    --out-dir /content/m3dgs/eval_results_v3 \
    --runs-dir /content/m3dgs/eval_runs_v3 \
    --max-legs 60 \
    --max-steps-per-leg 1400 \
    --budget-s 2400 \
    --resume \
    | tee -a /content/m3dgs/logs/step3_eval.log
fi

kill "$EVAL_PID" 2>/dev/null || true
wait "$EVAL_PID" 2>/dev/null || true

# ---------------- STEP 4a: EXPORT V3 STATEFUL ONNX ----------------
mark "STEP4A_EXPORT_ONNX"
python3 /content/m3dgs/src/export_dreamer_onnx.py \
  --ckpt /content/m3dgs/runs/v3_stage2_online/latest.pkl \
  --out /content/m3dgs/verify/dreamer_m1_policy_v3.onnx \
  | tee /content/m3dgs/logs/step4a_onnx.log

# ---------------- STEP 4b: RENDER 720P ORIGINAL 3DGS VIDEOS ----------------
mark "STEP4B_RENDER_3DGS_VIDEO"
# Stop gs3d_server to give render_3dgs_video full GPU VRAM
pkill -f "[g]s3d_server.py" || true
sleep 2
EPS=($(ls /content/m3dgs/eval_results_v3/leg-*.npz | sort))
python3 /content/m3dgs/src/render_3dgs_video.py \
  --scene /content/m3dgs/data/atec_3dgs_full.npz \
  --index /content/m3dgs/data/atec_3dgs_index.npz \
  --episodes "${EPS[@]}" \
  --out-mp4 /content/m3dgs/eval_results_v3/m1_stair_dreamer3dgs_v3_6x.mp4 \
  --keyframes-dir /content/m3dgs/eval_results_v3/keyframes \
  --fps 30 --stride 1 --width 1280 --height 720 \
  | tee /content/m3dgs/logs/step4b_render.log

# Also build concise 720p showcase clip (stride=2 @ 30fps)
python3 /content/m3dgs/src/render_3dgs_video.py \
  --scene /content/m3dgs/data/atec_3dgs_full.npz \
  --index /content/m3dgs/data/atec_3dgs_index.npz \
  --episodes "${EPS[@]}" \
  --out-mp4 /content/m3dgs/eval_results_v3/m1_stair_dreamer3dgs_v3_showcase.mp4 \
  --fps 30 --stride 2 --width 1280 --height 720 \
  | tee -a /content/m3dgs/logs/step4b_render.log

mark "ALL_V3_COMPLETE"
cat /content/m3dgs/eval_results_v3/summary.json
ls -lh /content/m3dgs/verify/dreamer_m1_policy_v3.onnx /content/m3dgs/eval_results_v3/*.mp4 /content/m3dgs/eval_results_v3/keyframes/*.jpg
