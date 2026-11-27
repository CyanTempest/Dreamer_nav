#!/bin/bash
# Resumable chunked upload of atec_3dgs_full.npz (1.2G) to the Colab session, then 3dgs_mmap unpack (runs ON hpf_4090).
# A single 1.2G ssh stream through the Colab proxy tends to drop (exit 255); each 128M chunk is md5-checked and retried.
set -euo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
export MV4_SESSION="${MV4_SESSION:-mx3dgs4}"
vm() { bash "$BASE/ops/mux.sh" "$@"; }
SRC="$BASE/data/atec_3dgs_full.npz"
DST=/content/m3dgs/data/atec_3dgs_full.npz
CH=$((128 * 1024 * 1024))
SIZE=$(stat -c %s "$SRC")
N=$(( (SIZE + CH - 1) / CH ))

echo "[upload_3dgs] $SIZE bytes in $N chunks of 128M"
for ((i=0; i<N; i++)); do
  want=$(dd if="$SRC" bs=$CH skip=$i count=1 2>/dev/null | md5sum | awk '{print $1}')
  for try in 1 2 3 4 5; do
    have=$(vm "dd if=$DST bs=$CH skip=$i count=1 2>/dev/null | md5sum | awk '{print \$1}'" || echo none)
    if [[ "$have" == "$want" ]]; then echo "  chunk $i/$N ok"; break; fi
    echo "  chunk $i/$N upload (try $try)"
    dd if="$SRC" bs=$CH skip=$i count=1 2>/dev/null | vm "dd of=$DST bs=$CH seek=$i conv=notrunc 2>/dev/null" || sleep 5
  done
  [[ "$have" == "$want" ]] || { have=$(vm "dd if=$DST bs=$CH skip=$i count=1 2>/dev/null | md5sum | awk '{print \$1}'"); [[ "$have" == "$want" ]]; }
done
vm "truncate -s $SIZE $DST"

LOCAL_SHA=$(sha256sum "$SRC" | awk '{print $1}')
REMOTE_SHA=$(vm "sha256sum $DST | awk '{print \$1}'")
echo "[upload_3dgs] sha256 hpf=$LOCAL_SHA vm=$REMOTE_SHA"
[[ "$LOCAL_SHA" == "$REMOTE_SHA" ]]

echo "[upload_3dgs] Unpacking 3dgs_mmap..."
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

echo "[upload_3dgs] Waiting for install.ready and navenv.ready..."
vm 'while [[ ! -f /content/val/install.ready || ! -f /content/navenv.ready ]]; do
  echo "  [wait $(date +%H:%M:%S)] install=$(cat /content/val/install.exit 2>/dev/null || echo run) navenv=$(cat /content/navenv.exit 2>/dev/null || echo run)"
  if [[ -f /content/val/install.exit && "$(cat /content/val/install.exit)" != "0" ]]; then echo "INSTALL_FAILED"; tail -n 30 /content/val/install.log; exit 1; fi
  sleep 15
done
echo "STAGE_V3_ALL_READY"'
