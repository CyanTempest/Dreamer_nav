#!/bin/bash
set -euo pipefail
cd /content
v=/content/val
mkdir -p "$v" /tmp/m3dgs
chmod 1777 /tmp/m3dgs

# 1. Parallel download CustomWorldBundle.pak + install gsplat into system python (which has PyTorch CUDA)
curl -fsSL --retry 3 --max-time 240 http://39.96.31.125:18080/matrix/v1.1.2/Linux/CustomWorldBundle.pak -o "$v/CustomWorldBundle.pak" &
pid_pak=$!

(
  python3 -c "import torch, gsplat; print(\"gsplat already ready\", torch.__version__, gsplat.__version__)" 2>/dev/null || {
    pip install -q --no-input gsplat pillow imageio imageio-ffmpeg scipy
  }
  python3 -c "import torch, gsplat; assert torch.cuda.is_available(); print(\"GS3D_PY_OK\", torch.__version__, gsplat.__version__)"
) > /content/val/gsplat.log 2>&1 &
pid_gs=$!

while [[ ! -s "$v/system.exit" ]]; do sleep 2; done
[[ $(cat "$v/system.exit") == 0 ]]
while [[ ! -s /content/matrix-v4-private.tar.gz.sha256 ]]; do sleep 2; done
MATRIX_SCENE=full bash "$v/setup/colab_setup.sh" collect

wait "$pid_pak"
echo "e9de0f83b8eb9d9b454ce3149bbb1641eaa79081a0f2a935efadbe001574d7b6  /content/val/CustomWorldBundle.pak" | sha256sum -c -
wait "$pid_gs"
touch /content/val/install.ready
echo "INSTALL_VM_OK"
