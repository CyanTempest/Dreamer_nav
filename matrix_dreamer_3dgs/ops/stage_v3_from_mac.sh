#!/bin/bash
# Bootstrap and stage MATRiX v1.1.2 + 42.6M 3DGS + v2 ckpt + v3 src/ops onto Colab L4 [mx3dgs3]
# Driven from Mac (authenticated Colab CLI), streaming large binary assets directly from hpf_4090.
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
export MV4_SESSION="${MV4_SESSION:-mx3dgs3}"
MUX=(bash "$BASE/ops/mac_mux.sh")
HPF=(ssh -o BatchMode=yes -o ConnectTimeout=5 hpf_4090)
R='~/wang-sm/ATEC_NAV_WSM/research'

vm() { "${MUX[@]}" "$@"; }

echo "[stage_v3] 0. Creating directories & verifying VM hardware..."
vm "mkdir -p /content/val/setup /content/nav /content/collect /content/dreamerv3 /content/m3dgs/{src,ops,data,logs,runs,runs/v2_stage2_online,seed_data,v2_online_data,v3_focus_seed,v3_online_data,eval_results_v3,verify} /tmp/m3dgs; chmod 1777 /tmp/m3dgs; nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -h; df -h /content"

echo "[stage_v3] 1. Uploading envs/matrix_v4 + kicking off system & install_vm.sh..."
"${HPF[@]}" "tar -C $R/exp_nav3_matrix_v4/envs/matrix_v4 -cf - ." | vm "tar -C /content/val/setup -xf -"
vm 'nohup bash -c "bash /content/val/setup/colab_setup.sh system; echo \$? >/content/val/system.exit" </dev/null >/content/val/system.log 2>&1 &'
vm "cat >/content/val/install_vm.sh" < "$BASE/ops/install_vm.sh"
vm 'nohup bash -c "bash /content/val/install_vm.sh; echo \$? >/content/val/install.exit" </dev/null >/content/val/install.log 2>&1 &'

echo "[stage_v3] 2. Uploading nav4 + dreamerv3 + kicking off /content/navenv build..."
"${HPF[@]}" "tar -C $R/matrix_nav_r12/frozen -cf - nav4" | vm "tar -C /content/nav -xf -"
"${HPF[@]}" "tar -C ~/wang-sm/ATEC_NAV_WSM/dreamerv3 --exclude=.git --exclude=__pycache__ -cf - ." | vm "tar -C /content/dreamerv3 -xf -"
vm 'nohup bash -c "while [ ! -x /opt/matrix-v4-tools/bin/uv ]; do sleep 2; done; export UV_NO_PROGRESS=1; if [ ! -f /content/navenv.ready ]; then /opt/matrix-v4-tools/bin/uv venv --python 3.11.18 --managed-python /content/navenv && /opt/matrix-v4-tools/bin/uv pip install --python /content/navenv/bin/python -r /content/nav/nav4/colab/requirements.txt eclipse-zenoh==1.10.2 elements einops optax ninjax ruamel.yaml portal pillow imageio imageio-ffmpeg scipy && touch /content/navenv.ready; fi; echo \$? >/content/navenv.exit" </dev/null >/content/navenv.log 2>&1 &'

echo "[stage_v3] 3. Uploading collect helpers + local v3 src/ & ops/..."
"${HPF[@]}" "tar -C $R/exp_nav3_matrix_v4/matrix_v4/collect -cf - sensors.py control.py prepare.py QuickStart.js" | vm "tar -C /content/collect -xf -"
"${HPF[@]}" "tar -C $R/matrix_v4_val/scripts -cf - fit_step.py" | vm "tar -C /content/val -xf -"
tar -C "$BASE/src" --exclude=__pycache__ -cf - . | vm "tar -C /content/m3dgs/src -xf -"
tar -C "$BASE/ops" --exclude=__pycache__ -cf - . | vm "tar -C /content/m3dgs/ops -xf -"
vm "cp /content/m3dgs/ops/instance_3dgs.sh /content/m3dgs/ops/run_pool.py /content/m3dgs/ops/run_stage3_eval.py /content/m3dgs/src/ && chmod +x /content/m3dgs/src/instance_3dgs.sh /content/m3dgs/ops/instance_3dgs.sh"

echo "[stage_v3] 4. Streaming matrix-v4-private.tar.gz (230M) + sha256 check..."
"${HPF[@]}" "cat $R/matrix_v4_val/transfer/matrix-v4-private.tar.gz" | vm "cat >/content/matrix-v4-private.tar.gz.tmp && mv /content/matrix-v4-private.tar.gz.tmp /content/matrix-v4-private.tar.gz"
"${HPF[@]}" "cat $R/matrix_v4_val/transfer/matrix-v4-private.tar.gz.sha256" | vm "cat >/content/matrix-v4-private.tar.gz.sha256"
vm "cd /content && sha256sum -c matrix-v4-private.tar.gz.sha256"

echo "[stage_v3] 5. Streaming route/ground/windows/index..."
"${HPF[@]}" "tar -C $R/matrix_dreamer_3dgs/data --exclude=atec_3dgs_full.npz --exclude=gsplat_cache --exclude=seed_data --exclude=stage1_data --exclude=online_data --exclude=v2_online_data -cf - ." | vm "tar -C /content/m3dgs/data -xf -"
vm "cp /content/m3dgs/data/stairs_standing.json /content/val/stairs_standing.json"

echo "[stage_v3] 6. Streaming v2_stage2_online/latest.pkl (135M)..."
"${HPF[@]}" "cat $R/matrix_dreamer_3dgs/runs/v2_stage2_online/latest.pkl" | vm "cat >/content/m3dgs/runs/v2_stage2_online/latest.pkl.tmp && mv /content/m3dgs/runs/v2_stage2_online/latest.pkl.tmp /content/m3dgs/runs/v2_stage2_online/latest.pkl"
vm "ls -lh /content/m3dgs/runs/v2_stage2_online/latest.pkl"

echo "[stage_v3] 7. Streaming v2_online_data (454M, 44 full-course eps) for dual-replay..."
"${HPF[@]}" "tar -C $R/matrix_dreamer_3dgs/data/v2_online_data -cf - ." | vm "tar -C /content/m3dgs/v2_online_data -xf -"
vm "echo v2_online=\$(ls /content/m3dgs/v2_online_data/*.npz | wc -l)"

echo "[stage_v3] 8. Streaming full 42.6M Original 3DGS map (1.2G) + SHA256 verify..."
LOCAL_SHA=$("${HPF[@]}" "sha256sum $R/matrix_dreamer_3dgs/data/atec_3dgs_full.npz | awk '{print \$1}'")
"${HPF[@]}" "cat $R/matrix_dreamer_3dgs/data/atec_3dgs_full.npz" | vm "cat >/content/m3dgs/data/atec_3dgs_full.npz.tmp && mv /content/m3dgs/data/atec_3dgs_full.npz.tmp /content/m3dgs/data/atec_3dgs_full.npz"
REMOTE_SHA=$(vm "sha256sum /content/m3dgs/data/atec_3dgs_full.npz | awk '{print \$1}'")
echo "[stage_v3] atec_3dgs_full.npz sha256 hpf=$LOCAL_SHA vm=$REMOTE_SHA"
[[ "$LOCAL_SHA" == "$REMOTE_SHA" ]]

echo "[stage_v3] 8b. Unpacking 3dgs_mmap on Colab SSD for zero-RAM 42.6M 3DGS serving..."
vm 'python3 - << "PYEOF"
import numpy as np, pathlib, time
t0 = time.time()
out = pathlib.Path("/content/m3dgs/data/3dgs_mmap")
out.mkdir(parents=True, exist_ok=True)
d = np.load("/content/m3dgs/data/atec_3dgs_full.npz")
for k, dt in [("means", np.float32), ("quats", np.float16), ("scales", np.float16), ("rgba", np.uint8)]:
    arr = np.ascontiguousarray(d[k], dtype=dt)
    np.save(out / f"{k}.npy", arr)
    del arr
print(f"MMAP_UNPACK_OK in {time.time()-t0:.1f}s")
PYEOF'

echo "[stage_v3] Waiting for install.ready and navenv.ready..."
vm 'while [[ ! -f /content/val/install.ready || ! -f /content/navenv.ready ]]; do
  echo "  [wait $(date +%H:%M:%S)] system=$(cat /content/val/system.exit 2>/dev/null || echo run) install=$(cat /content/val/install.exit 2>/dev/null || echo run) navenv=$(cat /content/navenv.exit 2>/dev/null || echo run)"
  if [[ -f /content/val/install.exit && "$(cat /content/val/install.exit)" != "0" ]]; then echo "INSTALL_FAILED"; tail -n 30 /content/val/install.log; exit 1; fi
  if [[ -f /content/navenv.exit && "$(cat /content/navenv.exit)" != "0" ]]; then echo "NAVENV_FAILED"; tail -n 30 /content/navenv.log; exit 1; fi
  sleep 10
done
echo "STAGE_V3_ALL_READY"
ls -lh /content/val/CustomWorldBundle.pak /content/m3dgs/data/atec_3dgs_full.npz /content/m3dgs/runs/v2_stage2_online/latest.pkl'
