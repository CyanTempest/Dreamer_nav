#!/bin/bash
set -eu
base=$(cd "$(dirname "$0")/.." && pwd)
name=${MV4_SESSION:-mx3dgs3}
mkdir -p "$base/logs"
sock="$base/logs/$name.sock"
key="$HOME/.ssh/colab_v3_ed25519"
cli="/Users/amiao/.local/bin/colab"
if [[ ! -f "$key" ]]; then
  ssh-keygen -t ed25519 -N "" -f "$key" -C "colab-mx3dgs3" >/dev/null
fi
if ! ssh -S "$sock" -O check root@colab-runtime 2>/dev/null; then
  "$cli" sessions | grep -F "[$name]" >/dev/null
  ssh -MNf -S "$sock" -i "$key" -o ControlPersist=20m -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$base/logs/$name.known" \
    -o "ProxyCommand=$cli ssh -s $name -i $key --proxy-mode" root@colab-runtime
fi
exec ssh -T -S "$sock" -o ProxyCommand=false root@colab-runtime "$@"
