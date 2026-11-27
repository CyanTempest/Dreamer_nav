"""Parallel MATRiX v1.1.2 M1 [Stair] + Original 3DGS multi-worker pool (v4 Failure-Zone Curriculum + DR)."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import threading
import time
import numpy as np

# Extra sampling weight on challenging stair / downhill / curve / canopy windows
WINDOW_WEIGHTS = [
    2.2, 1.3, 1.0, 1.2, 1.2, 1.2, 1.4,
    1.2, 1.0, 1.0, 1.3, 1.4, 1.6, 2.2,
]

# v6 focused recovery curriculum on the user-edited route (stations from data_v6/station_map.json; names keep the
# old-route metres). v5 at focus 0.75 forgot the clean 297m segment, so stable segments keep some weight.
# (name, slot, s_lo, s_hi, weight)
FAILURE_ZONES = [
    ("start_plaza_near", 0, 0.15, 11.3, 0.20),  # old 0.75-12m
    ("start_plaza_far", 0, 11.3, 23.2, 0.05),  # old 12-24m
    ("flip_179m", 2, 167.0, 189.0, 0.06),  # old 168-190m
    ("tight_turn_190m", 3, 185.0, 196.9, 0.05),  # old 186-198m, edited tight turn
    ("stuck_247m", 4, 236.8, 252.8, 0.05),  # old 238-254m
    ("flip_297m", 4, 283.8, 297.8, 0.05),  # old 285-299m, v5 regression
    ("rev_394m", 7, 384.7, 402.7, 0.05),  # old 386-404m
    ("off_539m", 10, 527.0, 546.0, 0.10),  # old 528-548m
    ("stuck_693m", 12, 637.6, 695.7, 0.14),  # old 640-698m, incl. edited tight turn at ~671m
    ("stuck_693m_w13", 13, 680.7, 694.7, 0.05),  # old 683-697m
    ("finish_708m", 13, 692.7, 718.0, 0.20),  # old 695-721m
]


def load_pose_banks() -> tuple[dict[int, list[dict]], dict | None]:
    banks = {}
    for slot in range(14):
        fp = Path(f"/content/m3dgs/data/window_{slot:02d}.json")
        if fp.exists():
            entries = [e for e in json.loads(fp.read_text()) if "station_m" in e and "qpos" in e and "pd_joint_target" in e]
            entries.sort(key=lambda x: float(x["station_m"]))
            banks[slot] = entries
    fit075 = None
    cat_p = Path("/content/m3dgs/data/stairs_standing.json")
    if cat_p.exists():
        cat = json.loads(cat_p.read_text())
        if "fit-0.75" in cat:
            fit075 = dict(cat["fit-0.75"], station_m=0.75)
    return banks, fit075


def jitter_pose_yaw(pose: dict, yaw_delta_rad: float) -> dict:
    """Apply small world-Z yaw rotation to pose['qpos'][3:7] (w, x, y, z) on flat/mild spawns."""
    out = json.loads(json.dumps(pose))
    qpos = out.get("qpos")
    if not qpos or len(qpos) < 7 or abs(yaw_delta_rad) < 1e-4:
        return out
    qw, qx, qy, qz = [float(v) for v in qpos[3:7]]
    # Check pitch/roll small before yaw jitter so we never disturb steep-stair foot placement
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    if abs(pitch) > 0.12:
        return out
    hz = 0.5 * yaw_delta_rad
    cz, sz = math.cos(hz), math.sin(hz)
    # Left-multiply by q_z = (cz, 0, 0, sz)
    nw = cz * qw - sz * qz
    nx = cz * qx - sz * qy
    ny = cz * qy + sz * qx
    nz = cz * qz + sz * qw
    out["qpos"][3:7] = [nw, nx, ny, nz]
    return out


def count_steps(out_dir: Path) -> tuple[int, int]:
    eps, steps = 0, 0
    for p in out_dir.glob("*.npz"):
        try:
            d = np.load(p)
            steps += int(d["rgb"].shape[0])
            eps += 1
        except Exception:
            pass
    return eps, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--driver", choices=["expert_mix", "dreamer"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--duration-s", type=int, default=2400)
    ap.add_argument("--target-steps", type=int, default=25000)
    ap.add_argument("--max-steps", type=int, default=360)
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--focus-prob", type=float, default=0.55, help="Fraction of spawns focused on failure zones")
    ap.add_argument("--yaw-jitter-deg", type=float, default=18.0, help="Max +/- yaw jitter (deg) on flat focus spawns")
    ap.add_argument("--dr", action="store_true", help="Enable Sim2Real RGB/BEV/IMU/action domain randomization")
    ap.add_argument("--anti-stuck", choices=["on", "off"], default="off")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    banks, fit075 = load_pose_banks()
    end_epoch = int(time.time()) + args.duration_s
    stop = threading.Event()
    ep_counter = {"n": 0}
    lock = threading.Lock()
    probs = np.array(WINDOW_WEIGHTS, dtype=np.float64)
    probs /= probs.sum()
    f_probs = np.array([z[4] for z in FAILURE_ZONES], dtype=np.float64)
    f_probs /= f_probs.sum()

    def worker_fn(wid: int):
        rng = np.random.default_rng(args.seed + wid * 997)
        while not stop.is_set() and time.time() < end_epoch:
            with lock:
                ep_id = ep_counter["n"]
                ep_counter["n"] += 1
            ep_seed = int(args.seed + ep_id * 37 + wid)

            use_focus = (rng.random() < args.focus_prob) and len(banks) == 14
            if use_focus:
                z_name, slot, s_lo, s_hi, _ = FAILURE_ZONES[int(rng.choice(len(FAILURE_ZONES), p=f_probs))]
                cands = [e for e in banks[slot] if s_lo <= float(e["station_m"]) <= s_hi]
                if z_name == "start_plaza_near" and fit075 is not None and rng.random() < 0.35:
                    pose = fit075
                elif cands:
                    pose = cands[int(rng.integers(0, len(cands)))]
                elif z_name.startswith("start_plaza_") and fit075 is not None:
                    pose = fit075
                else:
                    pose = banks[slot][int(rng.integers(0, len(banks[slot])))]
                if args.yaw_jitter_deg > 0:
                    pose = jitter_pose_yaw(pose, math.radians(float(rng.uniform(-args.yaw_jitter_deg, args.yaw_jitter_deg))))
                run_dir = args.runs_dir / f"{args.driver}_w{wid}_ep{ep_id:04d}_{z_name}"
                run_dir.mkdir(parents=True, exist_ok=True)
                pose_json = run_dir / "pose.json"
                pose_json.write_text(json.dumps(pose))
                slot_arg = f"winpose:{slot}:{pose_json}"
            else:
                slot = int(rng.choice(14, p=probs))
                run_dir = args.runs_dir / f"{args.driver}_w{wid}_ep{ep_id:04d}_win{slot:02d}"
                slot_arg = str(slot)

            cmd = [
                "bash", "/content/m3dgs/src/instance_3dgs.sh",
                str(run_dir), str(wid), slot_arg, str(ep_seed),
                args.driver, str(args.out_dir), str(args.max_steps), str(end_epoch),
                ("--dr " if args.dr else "") + f"--anti-stuck {args.anti_stuck}",
            ]
            t0 = time.time()
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            tail = (res.stdout or "").strip().splitlines()[-2:]
            print(f"[pool w{wid}] ep={ep_id} slot={slot_arg.split(':')[0]} rc={res.returncode} dt={time.time()-t0:.1f}s | {chr(124).join(tail)}", flush=True)
            jp = run_dir / "ue.log"
            if jp.exists():
                jp.unlink(missing_ok=True)
            if args.target_steps > 0:
                eps, steps = count_steps(args.out_dir)
                if steps >= args.target_steps:
                    print(f"[pool] Reached target_steps={steps:,}/{args.target_steps:,} ({eps} eps), stopping pool!", flush=True)
                    stop.set()
                    break

    threads = []
    for wid in range(args.workers):
        t = threading.Thread(target=worker_fn, args=(wid,), daemon=False)
        t.start()
        threads.append(t)
        time.sleep(3.0)

    while any(t.is_alive() for t in threads):
        time.sleep(30.0)
        eps, steps = count_steps(args.out_dir)
        rem = max(0, end_epoch - int(time.time()))
        print(f"[pool status] driver={args.driver} eps={eps} total_steps={steps:,} remaining={rem}s", flush=True)
        if args.target_steps > 0 and steps >= args.target_steps:
            stop.set()

    for t in threads:
        t.join()
    eps, steps = count_steps(args.out_dir)
    print(f"[pool done] driver={args.driver} eps={eps} total_steps={steps:,}", flush=True)


if __name__ == "__main__":
    main()
