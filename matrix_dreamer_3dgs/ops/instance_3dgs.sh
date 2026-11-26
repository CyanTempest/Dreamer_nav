#!/bin/bash
# Isolated MATRiX v1.1.2 M1 [Stair] + Original 3DGS episode runner (supports parallel slots & full-course eval).
set -euo pipefail
[[ $(id -u) == 0 && -d /content/matrix-v4 && -f /content/val/CustomWorldBundle.pak ]]
r=/content/matrix-v4
m=/content/m3dgs
run=$1
worker_id=$2
window_slot=$3   # 0..13 for window_XX, or "full:<placement_name>" for Stage 3 full-course eval
seed=$4
driver=$5        # expert_mix | dreamer
out_dir=$6
max_steps=$7
end_epoch=${8:-0}
extra_flag=${9:-}

i=$m/instances/w${worker_id}
mkdir -p "$run" "$i" "$out_dir"
if [[ ! -e "$i/UeSim" ]]; then
  cp -al "$r/MATRiX_v1.1.2/." "$i/"
  rm -rf "$i/UeSim/Saved"
  install -d -o matrixv4 -g matrixv4 "$i/UeSim/Saved/DLCs"
  chown matrixv4:matrixv4 "$i/UeSim/Saved"
  ln /content/val/CustomWorldBundle.pak "$i/UeSim/Saved/DLCs/"
fi

js=$i/UeSim/Content/JavaScript
rm -f "$js"/col_cmd_*.js "$js/QuickStart.js"
cp /content/collect/QuickStart.js "$js/QuickStart.js"

if [[ "$window_slot" == winpose:* ]]; then
  rest=${window_slot#winpose:}
  slot=${rest%%:*}
  pose_json=${rest#*:}
  scene=$(printf "window_%02d" "$slot")
  python3 - "$i" "$scene" "$pose_json" "$run/spawn.json" <<'PYEOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "/content/collect")
import prepare
inst, scene, pose_path, out_meta = sys.argv[1:]
pose = json.loads(Path(pose_path).read_text())
prepare.configure(Path(inst), scene, pose)
cfg_p = Path(inst) / "UeSim/Content/model/config/config.json"
d = json.loads(cfg_p.read_text())
for s in d["robot"]["sensors"].values():
    if s["sensor_type"] == "airy":
        s["ignore_mounting_actor"] = False
cfg_p.write_text(json.dumps(d))
Path(out_meta).write_text(json.dumps(dict(pose, window=scene)))
PYEOF
  if [[ "$slot" -ge 13 ]]; then
    window_end="722.5"
  else
    window_end=$(python3 -c "print(min(722.5, ($slot + 2) * 50.0 - 2.0))")
  fi
elif [[ "$window_slot" == full:* ]]; then
  placement=${window_slot#full:}
  # Configure full-course zgws + placement via fit_step.py
  rm -rf "$i/External/zgws"
  install -d -o matrixv4 -g matrixv4 "$i/External/zgws"
  cp -al "$i/UeSim/Content/model/zgws/." "$i/External/zgws/"
  rm -f "$i/External/zgws/zgws.xml"
  cp "$i/UeSim/Content/model/zgws/zgws_atec_full.xml" "$i/External/zgws/zgws.xml"
  cp --remove-destination "$i/UeSim/Content/model/zgws/zgws_atec_robot_full.xml" "$i/External/zgws/zgws_atec_robot_full.xml"
  python3 - "$r/MATRiX_v1.1.2/UeSim/Content/model/config/config.json" "$i/UeSim/Content/model/config/config.json" "$i" <<'PY'
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
d["robot"].update(mujoco_model=f"{sys.argv[3]}/External/zgws/zgws.xml", zenoh_router="tcp/127.0.0.1:7447")
for s in d["robot"]["sensors"].values():
    if s["sensor_type"] == "airy":
        s["ignore_mounting_actor"] = False
t = Path(sys.argv[2]); t.unlink(missing_ok=True); t.write_text(json.dumps(d))
PY
  python3 /content/val/fit_step.py "$i" full "$placement"
  window_end="722.5"
else
  scene=$(printf "window_%02d" "$window_slot")
  "$r/venvs/bridge/bin/python" /content/collect/prepare.py "$i" "$m/data/${scene}.json" "$seed" "$run/spawn.json"
  # Ensure Airy sensors match R12 ignore_mounting_actor=False
  python3 - "$i/UeSim/Content/model/config/config.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
d = json.loads(p.read_text())
for s in d["robot"]["sensors"].values():
    if s["sensor_type"] == "airy":
        s["ignore_mounting_actor"] = False
p.write_text(json.dumps(d))
PY
  window_end=$(python3 -c "print(min(722.5, ($window_slot + 2) * 50.0))")
fi

chown -R matrixv4:matrixv4 "$run" "$i/External/zgws"
chmod a+r "$i/UeSim/Content/model/config/config.json" "$js/QuickStart.js"

shm=/dev/shm/m3dgs_$(basename "$run")_w${worker_id}
install -d -m 1777 "$shm"
unshare -Urnmi --propagation private bash -c 'ip link set lo up && mount --bind "$1" /dev/shm && exec sleep infinity' _ "$shm" &
holder=$!
ue=0
cleanup(){
  if (( ue )); then
    kill -TERM -- "-$ue" 2>/dev/null || true
    sleep 1
    kill -KILL -- "-$ue" 2>/dev/null || true
  fi
  kill "$holder" 2>/dev/null || true
  wait "$holder" 2>/dev/null || true
  rm -rf "$shm"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

enter=(nsenter -t "$holder" -n -m -i)
for k in {1..80}; do
  "${enter[@]}" ip -br addr show lo 2>/dev/null | grep -Fq "127.0.0.1" && [[ $(readlink /proc/"$holder"/ns/net) != $(readlink /proc/self/ns/net) ]] && break
  sleep .1
done

exec 8>"$m/renderer-start.lock"
while ! flock -n 8; do
  if (( end_epoch > 0 && $(date +%s) >= end_epoch )); then exit 4; fi
  sleep .5
done
ulimit -c 0
setsid "${enter[@]}" runuser -u matrixv4 -- env -u DISPLAY bash -c '
  source /content/matrix-v4/graphics.env
  export SDL_AUDIODRIVER=dummy
  cd "$1"
  exec ./UeSim.sh /Game/Maps/CustomWorld -RenderOffScreen -unattended -nosound -NoVSync -ResX=64 -ResY=64 -windowed -stdout -FullStdOutLogOutput "-abslog=$2/ue.log" "-port=$((7777+$3))" "-JsEnvDebugPort=$((9201+$3))" "-ini:Engine:[SystemSettings]:g.TimeoutForBlockOnRenderFence=240000" "-ExecCmds=g.TimeoutForBlockOnRenderFence 240000,r.ShadowQuality 0,r.PostProcessAAQuality 0,r.DefaultFeature.AntiAliasing 0,r.BloomQuality 0,r.MotionBlurQuality 0,r.SSR.Quality 0,r.ViewDistanceScale 0.3,sg.PostProcessQuality 0"
' _ "$i" "$run" "$worker_id" 8>&- >"$run/console.log" 2>&1 &
ue=$!

for k in {1..360}; do
  grep -aq "spawn settings source=config" "$run/console.log" && break
  kill -0 "$ue" || exit 3
  if (( end_epoch > 0 && $(date +%s) >= end_epoch )); then exit 4; fi
  sleep .5
done
flock -u 8
exec 8>&-

for k in {1..480}; do
  grep -aq "native runtime ready" "$run/console.log" && break
  kill -0 "$ue" || exit 3
  if (( end_epoch > 0 && $(date +%s) >= end_epoch )); then exit 4; fi
  sleep .5
done
grep -aq "native runtime ready" "$run/console.log"

export PYTHONPATH="$m/src:/content/nav:/content/collect:$r/MATRiX_v1.1.2/Tools"
export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS="cpu"
"${enter[@]}" /content/navenv/bin/python -u "$m/src/matrix_3dgs_worker.py" \
  --run "$run" --js "$js" --config "$i/UeSim/Content/model/config/config.json" \
  --output "$out_dir" --route "$m/data/route.npz" --ground "$m/data/ground.npy" \
  --driver "$driver" --worker-id "$worker_id" --seed "$seed" \
  --max-steps "$max_steps" --window-end "$window_end" --end-epoch "$end_epoch" $extra_flag &
worker=$!
dead_cnt=0
while kill -0 "$worker" 2>/dev/null; do
  if ! kill -0 "$ue" 2>/dev/null; then
    dead_cnt=$((dead_cnt + 1))
    if (( dead_cnt == 1 )); then echo "UE exited during active episode"; fi
    if (( dead_cnt >= 8 )); then kill -TERM "$worker" 2>/dev/null || true; sleep 1; kill -KILL "$worker" 2>/dev/null || true; break; fi
  fi
  sleep 1
done
wait "$worker"
