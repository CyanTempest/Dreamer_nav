#!/bin/bash
# Periodically mirror v6 checkpoint, online episodes, eval legs, ONNX and logs from the Colab VM to hpf_4090,
# so a reclaimed VM loses at most one interval. Runs ON hpf_4090 until the v6 pipeline ends (then one last pass).
# Uses `colab exec` + `colab download` (Jupyter HTTPS, ~3 MB/s); the ssh mux streams VM->hpf at only ~2 KB/s.
# Usage: MV4_SESSION=mx3dgs5 SYNC_EVERY_S=600 nohup bash ops/sync_v6_to_hpf.sh >logs/sync_v6.log 2>&1 &
set -uo pipefail

BASE="$(cd "$(dirname "$0")/.." && pwd)"
export MV4_SESSION="${MV4_SESSION:-mx3dgs5}"
EVERY=${SYNC_EVERY_S:-600}
cli="$HOME/.local/bin/colab"
WORK="$BASE/logs/sync_v6_work"
mkdir -p "$BASE/runs/v6_online" "$BASE/data/v6_online_data" "$BASE/eval_results_v6" "$BASE/logs/vm_v6" "$BASE/models" "$WORK"

log() { echo "[$(date +%H:%M:%S)] $*"; }

# VM side: snapshot single files, tar npz that hpf lacks, print "name md5" lines plus a STATE line.
cat >"$WORK/prepare.py" <<'PY'
import hashlib, os, shutil, tarfile
R = "/content/m3dgs"
OUT = "/content/sync"
os.makedirs(OUT, exist_ok=True)
final = os.environ.get("SYNC_FINAL") == "1"
have = set(open(f"{OUT}/have.txt").read().split()) if os.path.exists(f"{OUT}/have.txt") else set()

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

def emit(name):
    print(f"FILE {name} {md5(os.path.join(OUT, name))}", flush=True)

for src, name in [("runs/v6_online/latest.pkl", "latest.pkl"), ("runs/v6_online/metrics.jsonl", "metrics.jsonl"),
                  ("eval_results_v6/summary.json", "summary.json"), ("verify/v6_online.onnx", "v6_online.onnx")]:
    p = os.path.join(R, src)
    if not os.path.exists(p):
        continue
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        os.remove(dst)
    if name == "latest.pkl":
        os.link(p, dst)  # stable inode even if the trainer replaces latest.pkl meanwhile
    else:
        shutil.copy(p, dst)
    emit(name)

new = []
for d in ("v6_online_data", "eval_results_v6"):
    full = os.path.join(R, d)
    if not os.path.isdir(full):
        continue
    files = sorted((f for f in os.listdir(full) if f.endswith(".npz")), key=lambda f: os.path.getmtime(os.path.join(full, f)))
    if not final:
        files = files[:-1]  # newest may still be written
    new += [f"{d}/{f}" for f in files if f"{d}/{f}" not in have]
if new:
    with tarfile.open(f"{OUT}/new_npz.tar", "w") as t:
        for rel in new:
            t.add(os.path.join(R, rel), arcname=rel)
    emit("new_npz.tar")
with tarfile.open(f"{OUT}/logs.tar", "w") as t:
    for f in sorted(os.listdir(f"{R}/logs")):
        if f.startswith("v6_") or f == "gs3d_server.log":
            t.add(f"{R}/logs/{f}", arcname=f)
emit("logs.tar")

running = any("ops/run_v6_pipeline.sh" in open(f"/proc/{p}/cmdline", "rb").read().decode(errors="ignore")
              for p in os.listdir("/proc") if p.isdigit() and os.path.exists(f"/proc/{p}/cmdline"))
last = open(f"{R}/logs/v6_pipeline.log").read().strip().splitlines()[-1] if os.path.exists(f"{R}/logs/v6_pipeline.log") else ""
print(f"STATE {'RUNNING' if running else 'STOPPED'} {last}", flush=True)
PY

local_md5() { [[ -s "$1" ]] && md5sum "$1" | cut -d' ' -f1; }

# Download /content/sync/$1 to $2 unless $2 already has md5 $3; verify md5.
fetch() {
  local name=$1 dst=$2 sum=$3
  [[ "$(local_md5 "$dst")" == "$sum" ]] && return 0
  timeout 600 "$cli" download -s "$MV4_SESSION" "/content/sync/$name" "$dst.part" >/dev/null 2>&1
  if [[ "$(local_md5 "$dst.part")" == "$sum" ]]; then
    mv "$dst.part" "$dst"
    log "pulled $name ($(du -h "$dst" | cut -f1), md5 $sum)"
  else
    rm -f "$dst.part"
    log "WARN download/md5 failed for $name, retry next pass"
    return 1
  fi
}

sync_once() {
  (cd "$BASE/data" && ls v6_online_data/*.npz 2>/dev/null; cd "$BASE" && ls eval_results_v6/*.npz 2>/dev/null) >"$WORK/have.txt"
  timeout 120 "$cli" upload -s "$MV4_SESSION" "$WORK/have.txt" /content/sync/have.txt >/dev/null 2>&1 || true
  local env=()
  [[ ${1:-} == final ]] && env=(--env SYNC_FINAL=1)
  timeout 240 "$cli" exec -s "$MV4_SESSION" --timeout 180 "${env[@]}" -f "$WORK/prepare.py" >"$WORK/manifest.txt" 2>&1
  local state
  state=$(grep -a '^STATE ' "$WORK/manifest.txt" | tail -n 1)
  [[ -n "$state" ]] || { log "WARN prepare failed: $(tail -n 2 "$WORK/manifest.txt" | tr '\n' ' ')"; return 1; }
  while read -r _ name sum; do
    case $name in
      latest.pkl|metrics.jsonl) fetch "$name" "$BASE/runs/v6_online/$name" "$sum" ;;
      summary.json) fetch "$name" "$BASE/eval_results_v6/$name" "$sum" ;;
      v6_online.onnx) fetch "$name" "$BASE/models/$name" "$sum" ;;
      new_npz.tar)
        rm -f "$WORK/new_npz.tar"
        fetch "$name" "$WORK/new_npz.tar" "$sum" && tar -C "$WORK" -xf "$WORK/new_npz.tar" \
          && { mv "$WORK"/v6_online_data/*.npz "$BASE/data/v6_online_data/" 2>/dev/null
               mv "$WORK"/eval_results_v6/*.npz "$BASE/eval_results_v6/" 2>/dev/null
               log "npz now: online=$(ls "$BASE/data/v6_online_data" | wc -l) eval=$(ls "$BASE"/eval_results_v6/*.npz 2>/dev/null | wc -l)"; } ;;
      logs.tar)
        rm -f "$WORK/logs.tar"
        fetch "$name" "$WORK/logs.tar" "$sum" && tar -C "$BASE/logs/vm_v6" -xf "$WORK/logs.tar" ;;
    esac
  done < <(grep -a '^FILE ' "$WORK/manifest.txt")
  echo "${state#STATE }"
}

log "sync start for [$MV4_SESSION], every ${EVERY}s"
fails=0
while true; do
  state=$(sync_once | tee /dev/stderr | tail -n 1)
  if [[ "$state" != RUNNING* && "$state" != STOPPED* ]]; then
    fails=$((fails + 1))
    log "WARN pass failed ($fails)"
    if ! "$cli" sessions 2>/dev/null | grep -qF "[$MV4_SESSION]"; then
      log "SESSION_GONE [$MV4_SESSION]; stop"
      exit 1
    fi
    sleep 60
    continue
  fi
  fails=0
  log "state: $state"
  if [[ "$state" == STOPPED* ]]; then
    log "pipeline ended, final sync"
    sync_once final >&2
    log "SYNC_FINAL_DONE ckpt=$(local_md5 "$BASE/runs/v6_online/latest.pkl")" \
        "online_eps=$(ls "$BASE/data/v6_online_data" | wc -l) eval_legs=$(ls "$BASE"/eval_results_v6/*.npz 2>/dev/null | wc -l)"
    exit 0
  fi
  sleep "$EVERY"
done
