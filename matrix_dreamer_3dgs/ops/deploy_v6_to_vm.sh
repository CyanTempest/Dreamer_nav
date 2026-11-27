#!/bin/bash
# Swap the Colab VM to the v6 route data + code (old data kept in /content/m3dgs/data_v4) and launch run_v6_pipeline.sh.
# Runs ON hpf_4090. Usage: BASE_CKPT=/content/m3dgs/runs/v4_online/latest.pkl ONLINE_S=3600 bash ops/deploy_v6_to_vm.sh
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
export MV4_SESSION="${MV4_SESSION:-mx3dgs4}"
vm() { bash "$BASE/ops/mux.sh" "$@"; }
BASE_CKPT=${BASE_CKPT:?set BASE_CKPT}
ONLINE_S=${ONLINE_S:-3600}

echo "[deploy_v6] 0. Refusing to deploy while another pipeline/eval is running..."
busy=$(vm 'ps -eo args= | grep -E "^(bash /content/m3dgs/ops/run_v[0-9]+_pipeline|/content/navenv/bin/python -u /content/m3dgs/(src/dreamer_3dgs_server|ops/run_stage3_eval|ops/run_pool))" || true')
[[ -z "$busy" ]] || { echo "BUSY: $busy"; exit 1; }

echo "[deploy_v6] 1. Backing up old route data to /content/m3dgs/data_v4 (once)..."
vm 'set -e; cd /content/m3dgs; if [ ! -d data_v4 ]; then mkdir data_v4 && cp data/route.npz data/ground.npy data/window_*.json data/stairs_standing.json data_v4/ && cp /content/val/stairs_standing.json data_v4/val_stairs_standing.json; fi; ls data_v4 | wc -l'

echo "[deploy_v6] 2. Uploading v6 route data..."
tar -C "$BASE/data_v6" -cf - route.npz ground.npy stairs_standing.json $(cd "$BASE/data_v6" && ls window_*.json) \
  | vm "tar -C /content/m3dgs/data -xf - && cp /content/m3dgs/data/stairs_standing.json /content/val/stairs_standing.json"

echo "[deploy_v6] 3. Uploading src/ & ops/..."
tar -C "$BASE/src" --exclude=__pycache__ -cf - . | vm "tar -C /content/m3dgs/src -xf -"
tar -C "$BASE/ops" --exclude=__pycache__ -cf - . | vm "tar -C /content/m3dgs/ops -xf -"
vm "cp /content/m3dgs/ops/instance_3dgs.sh /content/m3dgs/ops/run_pool.py /content/m3dgs/ops/run_stage3_eval.py /content/m3dgs/src/ && chmod +x /content/m3dgs/src/instance_3dgs.sh /content/m3dgs/ops/*.sh"

echo "[deploy_v6] 4. Verifying checksums..."
local_sums=$(cd "$BASE" && md5sum data_v6/route.npz data_v6/ground.npy src/matrix_3dgs_worker.py src/reward_referee.py ops/run_pool.py ops/run_stage3_eval.py ops/relabel_rewards.py ops/run_v6_pipeline.sh | awk '{print $1}')
vm_sums=$(vm "cd /content/m3dgs && md5sum data/route.npz data/ground.npy src/matrix_3dgs_worker.py src/reward_referee.py src/run_pool.py src/run_stage3_eval.py ops/relabel_rewards.py ops/run_v6_pipeline.sh | awk '{print \$1}'")
[[ "$local_sums" == "$vm_sums" ]] || { echo "CHECKSUM_MISMATCH"; diff <(echo "$local_sums") <(echo "$vm_sums"); exit 1; }
vm "ls -la $BASE_CKPT /tmp/m3dgs/gs3d.sock"

echo "[deploy_v6] 5. Launching run_v6_pipeline.sh (BASE_CKPT=$BASE_CKPT ONLINE_S=$ONLINE_S)..."
vm "BASE_CKPT=$BASE_CKPT ONLINE_S=$ONLINE_S POOL_SEED=${POOL_SEED:-7100} setsid nohup bash /content/m3dgs/ops/run_v6_pipeline.sh </dev/null >/content/m3dgs/logs/v6_master.log 2>&1 & sleep 3; pgrep -af run_v6_pipeline"
echo "DEPLOY_V6_OK"
