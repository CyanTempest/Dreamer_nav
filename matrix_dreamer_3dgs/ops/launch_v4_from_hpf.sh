#!/bin/bash
# Refresh src/ops on the Colab session, start the 3DGS server and launch run_v4_pipeline.sh (runs ON hpf_4090).
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
export MV4_SESSION="${MV4_SESSION:-mx3dgs4}"
vm() { bash "$BASE/ops/mux.sh" "$@"; }

echo "[launch_v4] 1. Refreshing src/ & ops/..."
tar -C "$BASE/src" --exclude=__pycache__ -cf - . | vm "tar -C /content/m3dgs/src -xf -"
tar -C "$BASE/ops" --exclude=__pycache__ -cf - . | vm "tar -C /content/m3dgs/ops -xf -"
vm "cp /content/m3dgs/ops/instance_3dgs.sh /content/m3dgs/ops/run_pool.py /content/m3dgs/ops/run_stage3_eval.py /content/m3dgs/src/ && chmod +x /content/m3dgs/src/instance_3dgs.sh /content/m3dgs/ops/*.sh"

echo "[launch_v4] 2. Installing gsplat + starting gs3d_server..."
vm 'python3 -c "import gsplat" 2>/dev/null || pip install -q --no-input gsplat
mkdir -p /content/m3dgs/logs /tmp/m3dgs; chmod 1777 /tmp/m3dgs
if [ ! -S /tmp/m3dgs/gs3d.sock ]; then
  nohup python3 /content/m3dgs/src/gs3d_server.py \
    --scene /content/m3dgs/data/atec_3dgs_full.npz \
    --index /content/m3dgs/data/atec_3dgs_index.npz \
    --sock /tmp/m3dgs/gs3d.sock \
    --radius 28.0 </dev/null >/content/m3dgs/logs/gs3d_server.log 2>&1 &
fi'

echo "[launch_v4] 3. Launching run_v4_pipeline.sh..."
vm 'nohup bash /content/m3dgs/ops/run_v4_pipeline.sh </dev/null >/content/m3dgs/logs/v4_master.log 2>&1 &
sleep 2; pgrep -af run_v4_pipeline'
echo "LAUNCH_V4_OK"
