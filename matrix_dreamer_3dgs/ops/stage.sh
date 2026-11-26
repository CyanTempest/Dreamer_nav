#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MV4_SESSION=${MV4_SESSION:-mx3dgs}
mux=(bash ops/mux.sh)
vm(){ "${mux[@]}" "$@"; }

vm "mkdir -p /content/{nav,collect,val,dreamerv3,m3dgs/src,m3dgs/data,m3dgs/raw_logs/r11,m3dgs/raw_logs/r12}"

echo "[stage] Uploading nav4 + dreamerv3..."
tar -C ../matrix_nav_r12/frozen -cf - nav4 | vm "tar -C /content/nav -xf -"
tar -C ~/wang-sm/ATEC_NAV_WSM/dreamerv3 --exclude=.git --exclude=__pycache__ -cf - . | vm "tar -C /content/dreamerv3 -xf -"

echo "[stage] Kicking off /content/navenv (JAX CUDA + DreamerV3 + Zenoh) build on VM..."
vm 'nohup bash -c "while [ ! -x /opt/matrix-v4-tools/bin/uv ]; do sleep 2; done; export UV_NO_PROGRESS=1; if [ ! -f /content/navenv.ready ]; then /opt/matrix-v4-tools/bin/uv venv --python 3.11.18 --managed-python /content/navenv && /opt/matrix-v4-tools/bin/uv pip install --python /content/navenv/bin/python -r /content/nav/nav4/colab/requirements.txt eclipse-zenoh==1.10.2 elements einops optax ninjax ruamel.yaml portal pillow imageio imageio-ffmpeg scipy && touch /content/navenv.ready; fi; echo \$? >/content/navenv.exit" </dev/null >/content/navenv.log 2>&1 &'

echo "[stage] Uploading collect/val helpers + matrix_dreamer_3dgs/src + ops..."
tar -C ../exp_nav3_matrix_v4/matrix_v4/collect -cf - sensors.py control.py prepare.py QuickStart.js | vm "tar -C /content/collect -xf -"
tar -C ../matrix_v4_val/scripts -cf - fit_step.py | vm "tar -C /content/val -xf -"
tar -C src --exclude=__pycache__ -cf - . | vm "tar -C /content/m3dgs/src -xf -"
tar -C ops -cf - instance_3dgs.sh run_pool.py run_stage3_eval.py | vm "tar -C /content/m3dgs/src -xf -"
vm "chmod +x /content/m3dgs/src/instance_3dgs.sh"

echo "[stage] Uploading route/ground/windows..."
tar -C data --exclude=atec_3dgs_full.npz -cf - . | vm "tar -C /content/m3dgs/data -xf -"
vm "cp /content/m3dgs/data/stairs_standing.json /content/val/stairs_standing.json"

echo "[stage] Uploading R11 & R12 MATRiX legs (steps-*.npz + end.json only, no MP4/shots)..."
tar -C ../matrix_nav_r11/results --exclude="*.mp4" --exclude="*.jpg" --exclude="shots" --exclude="calibration" --exclude="ue.log" --exclude="console.log" --exclude="camera.log" -cf - . | vm "tar -C /content/m3dgs/raw_logs/r11 -xf -"
tar -C ../matrix_nav_r12/results --exclude="*.mp4" --exclude="*.jpg" --exclude="shots" --exclude="calibration" --exclude="ue.log" --exclude="console.log" --exclude="camera.log" -cf - . | vm "tar -C /content/m3dgs/raw_logs/r12 -xf -"

echo "[stage] Uploading full Original 3DGS map (1.28 GB)..."
LOCAL_SHA=$(sha256sum data/atec_3dgs_full.npz | awk '{print $1}')
REMOTE_SHA=$(vm "sha256sum /content/m3dgs/data/atec_3dgs_full.npz 2>/dev/null | awk '{print \$1}'" || true)
if [[ "$LOCAL_SHA" != "$REMOTE_SHA" ]]; then
  vm "cat >/content/m3dgs/data/atec_3dgs_full.npz.tmp && mv /content/m3dgs/data/atec_3dgs_full.npz.tmp /content/m3dgs/data/atec_3dgs_full.npz" < data/atec_3dgs_full.npz
  REMOTE_SHA=$(vm "sha256sum /content/m3dgs/data/atec_3dgs_full.npz | awk '{print \$1}'")
fi
echo "atec_3dgs_full.npz sha256 local=$LOCAL_SHA remote=$REMOTE_SHA"
[[ "$LOCAL_SHA" == "$REMOTE_SHA" ]]
echo "STAGE_COMPLETE"
