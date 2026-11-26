#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MV4_SESSION=${MV4_SESSION:-mx3dgs}
cli="$HOME/.local/bin/colab"
mux=(bash ops/mux.sh)

if ! "$cli" sessions | grep -q "^\[$MV4_SESSION\]"; then
  echo "Creating Colab ${MV4_GPU:-L4} session [$MV4_SESSION]..."
  "$cli" new -s "$MV4_SESSION" --gpu "${MV4_GPU:-L4}"
  "$cli" sessions | grep -q "^\[$MV4_SESSION\]" || { echo "Failed to allocate any GPU session"; exit 1; }
  sleep 4
fi
"$cli" usage | tee "logs/$MV4_SESSION.usage"
cp "logs/$MV4_SESSION.usage" logs/start_usage

# Start watchdog if not already running for this session
if ! pgrep -f "matrix_dreamer_3dgs/ops/watchdog.sh" >/dev/null 2>&1; then
  nohup bash ops/watchdog.sh </dev/null >/dev/null 2>&1 &
  echo "Watchdog started (pid=$!)"
fi

"${mux[@]}" "mkdir -p /content/val/setup /content/m3dgs/{src,data,logs,runs,seed_data,stage1_data,online_data,eval_results,verify} /tmp/m3dgs; chmod 1777 /tmp/m3dgs; nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -h; df -h /content"
tar -C ../exp_nav3_matrix_v4/envs/matrix_v4 -cf - . | "${mux[@]}" "tar -C /content/val/setup -xf -"
"${mux[@]}" 'nohup bash -c "bash /content/val/setup/colab_setup.sh system; echo \$? >/content/val/system.exit" </dev/null >/content/val/system.log 2>&1 &'
"${mux[@]}" "cat >/content/val/install_vm.sh" < ops/install_vm.sh
"${mux[@]}" 'nohup bash -c "bash /content/val/install_vm.sh; echo \$? >/content/val/install.exit" </dev/null >/content/val/install.log 2>&1 &'
for f in ../matrix_v4_val/transfer/matrix-v4-private.tar.gz{,.sha256}; do
  n=${f##*/}
  echo "Uploading $n..."
  "${mux[@]}" "cat >/content/$n.tmp && mv /content/$n.tmp /content/$n" < "$f"
done
"${mux[@]}" "cd /content && sha256sum -c matrix-v4-private.tar.gz.sha256"
echo "BOOTSTRAP_UPLOADED"
