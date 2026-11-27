#!/bin/bash
# Fresh Colab L4 -> stage MATRiX/3DGS -> upload base ckpt -> start gs3d_server -> deploy v6 -> mirror results to hpf.
# Runs ON hpf_4090. Usage: MV4_SESSION=mx3dgs5 ONLINE_S=7200 nohup bash ops/relaunch_v6.sh >logs/relaunch_v6.log 2>&1 &
# Resume an interrupted v6 run: BASE_CKPT_LOCAL=runs/v6_online_part1/latest.pkl PREV_DATA=data/v6_online_data_part1
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE"
export MV4_SESSION="${MV4_SESSION:-mx3dgs5}"
ONLINE_S=${ONLINE_S:-7200}
BASE_CKPT_LOCAL=${BASE_CKPT_LOCAL:-runs/v4_online/latest.pkl}
PREV_DATA=${PREV_DATA:-}
cli="$HOME/.local/bin/colab"
vm() { bash "$BASE/ops/mux.sh" "$@"; }
mark() { echo "[$(date +%H:%M:%S)] $*"; }

mark "1. Colab L4 session [$MV4_SESSION]"
# asia-southeast1 (ass1) L4s were reclaimed after 1-8 h three times on 11-27/28, while us-west4 ones survived;
# re-roll the allocation a few times to avoid that region.
ROLLS=${ROLLS:-6}
for ((try=1; try<=ROLLS; try++)); do
  if ! "$cli" sessions | grep -qF "[$MV4_SESSION]"; then
    "$cli" new -s "$MV4_SESSION" --gpu L4 2>&1 | grep -avE "^[│╭╰]" | tail -n 3 || true
    if ! "$cli" sessions | grep -qF "[$MV4_SESSION]"; then
      mark "no L4 allocated (try $try/$ROLLS), waiting 60s"
      sleep 60
      continue
    fi
    sleep 4
  fi
  ep=$("$cli" sessions | grep -F "[$MV4_SESSION]" | awk '{print $2}')
  mark "allocated $ep"
  [[ "$ep" != *-ass1* || $try == "$ROLLS" ]] && break
  mark "region ass1, re-rolling"
  timeout 120 "$cli" stop -s "$MV4_SESSION" || true
  sleep 10
done
"$cli" sessions | grep -qF "[$MV4_SESSION]" || { mark "ERROR no L4 allocated after $ROLLS tries"; exit 1; }
"$cli" usage | tee "logs/$MV4_SESSION.usage"
# The balance is account-wide (other projects run A100/L4 on it too), so only the wall cap is meaningful here.
M3DGS_WALL_CAP=${M3DGS_WALL_CAP:-21600} M3DGS_DELTA_CAP=${M3DGS_DELTA_CAP:-1000} \
  nohup bash ops/watchdog.sh </dev/null >/dev/null 2>&1 &

mark "2. Staging MATRiX + 3DGS + v2 data"
# The single 1.2G 3DGS stream (step 8) usually drops through the Colab proxy; the chunked uploader resumes it.
bash ops/stage_from_hpf.sh || { mark "stage_from_hpf failed, resuming 3DGS upload in chunks"; bash ops/upload_3dgs_chunked.sh; }

mark "3. Uploading base checkpoint $BASE_CKPT_LOCAL"
sum=$(md5sum "$BASE_CKPT_LOCAL" | cut -d' ' -f1)
vm "mkdir -p /content/m3dgs/runs/base"
vm "cat >/content/m3dgs/runs/base/latest.pkl.tmp && mv /content/m3dgs/runs/base/latest.pkl.tmp /content/m3dgs/runs/base/latest.pkl" \
  <"$BASE_CKPT_LOCAL"
[[ "$(vm "md5sum /content/m3dgs/runs/base/latest.pkl | cut -d' ' -f1")" == "$sum" ]] || { mark "ERROR base ckpt md5"; exit 1; }
if [[ -n "$PREV_DATA" ]]; then
  mark "3b. Uploading $(ls "$PREV_DATA" | wc -l) episodes of the interrupted run from $PREV_DATA"
  tar -C "$PREV_DATA" -cf - . | vm "mkdir -p /content/m3dgs/v6_prev_online_data && tar -C /content/m3dgs/v6_prev_online_data -xf -"
  [[ "$(vm "ls /content/m3dgs/v6_prev_online_data | wc -l")" == "$(ls "$PREV_DATA" | wc -l)" ]] || { mark "ERROR prev data count"; exit 1; }
fi

mark "4. Starting gs3d_server"
vm 'python3 -c "import gsplat" 2>/dev/null || pip install -q --no-input gsplat
mkdir -p /content/m3dgs/logs /tmp/m3dgs; chmod 1777 /tmp/m3dgs
if [ ! -S /tmp/m3dgs/gs3d.sock ]; then
  nohup python3 /content/m3dgs/src/gs3d_server.py \
    --scene /content/m3dgs/data/atec_3dgs_full.npz \
    --index /content/m3dgs/data/atec_3dgs_index.npz \
    --sock /tmp/m3dgs/gs3d.sock \
    --radius 28.0 </dev/null >/content/m3dgs/logs/gs3d_server.log 2>&1 &
fi'
for ((i=0; i<150; i++)); do
  vm "test -S /tmp/m3dgs/gs3d.sock" && break
  sleep 4
done

mark "5. Deploying v6 (ONLINE_S=$ONLINE_S)"
BASE_CKPT=/content/m3dgs/runs/base/latest.pkl ONLINE_S=$ONLINE_S bash ops/deploy_v6_to_vm.sh

mark "6. Mirroring to hpf every 5 min"
SYNC_EVERY_S=${SYNC_EVERY_S:-300} nohup bash ops/sync_v6_to_hpf.sh </dev/null >logs/sync_v6.log 2>&1 &
mark "RELAUNCH_V6_OK (sync pid=$!)"
