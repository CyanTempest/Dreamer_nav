"""Stage 3: Full-Course 0.75m -> 721.83m Deterministic Eval on MATRiX v1.1.2 M1 [Stair] + Original 3DGS.

Uses exact fit-0.75 start pose + all 672 MuJoCo-verified standing poses from window_00..13.json
inside their matching 100m full-resolution MuJoCo physics slices (zero OOM on 12 GB RAM VMs)
with full 42.6M-splat Original 3DGS front-cam + native Dual-Airy GPU LiDAR BEV.
Supports --resume to seamlessly continue across time-budgeted segments until 721.83m finish.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np


def load_window_banks() -> dict[int, list[dict]]:
    banks = {}
    for slot in range(14):
        fp = Path(f"/content/m3dgs/data/window_{slot:02d}.json")
        entries = [e for e in json.loads(fp.read_text()) if "station_m" in e and "qpos" in e and "pd_joint_target" in e]
        entries.sort(key=lambda x: float(x["station_m"]))
        banks[slot] = entries
    return banks


def pick_slot_and_pose(station_m: float, banks: dict[int, list[dict]]) -> tuple[int, dict]:
    best_slot = min(13, max(0, int((station_m - 5.0) // 50.0)))
    for cand in (best_slot, min(13, best_slot + 1), max(0, best_slot - 1)):
        for e in banks[cand]:
            if float(e["station_m"]) >= station_m:
                return cand, e
    return 13, banks[13][-1]


def count_escapes(episode) -> int:
    if "escape" not in episode:
        return 0
    edges = np.diff(episode["escape"].astype(np.int8), prepend=0)
    return int(np.count_nonzero(edges == 1))


def write_summary(out_dir: Path, finish_s: float, legs: list[dict], prev_elapsed: float, t0: float) -> dict:
    assists = sum(1 for l in legs if l["reason"] not in ("finish", "window_handoff", "time_limit") and l["s_max"] < finish_s - 0.5)
    handoffs = sum(1 for l in legs if l["reason"] == "window_handoff")
    reached = max([l["s_max"] for l in legs], default=0.0)
    summary = {
        "finish_m": round(finish_s, 2),
        "reached_m": round(reached, 2),
        "finished": bool(reached >= finish_s - 0.5),
        "num_legs": len(legs),
        "assists": assists,
        "window_handoffs": handoffs,
        "total_steps": sum(l["steps"] for l in legs),
        "max_continuous_m": round(max([l["travel_m"] for l in legs], default=0.0), 2),
        "elapsed_s": round(prev_elapsed + (time.time() - t0), 1),
        "legs": legs,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("/content/m3dgs/eval_results"))
    ap.add_argument("--runs-dir", type=Path, default=Path("/content/m3dgs/eval_runs"))
    ap.add_argument("--max-legs", type=int, default=60)
    ap.add_argument("--max-steps-per-leg", type=int, default=1400)
    ap.add_argument("--budget-s", type=int, default=3300)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--anti-stuck", choices=["on", "off"], default="on")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    z = np.load("/content/m3dgs/data/route.npz")
    finish_s = float(z["gates"][-1])
    catalog = json.loads(Path("/content/m3dgs/data/stairs_standing.json").read_text())
    banks = load_window_banks()
    total_poses = sum(len(v) for v in banks.values())

    legs = []
    start_idx = 0
    station = 0.75
    prev_elapsed = 0.0
    summary_path = args.out_dir / "summary.json"
    if args.resume and summary_path.exists():
        old = json.loads(summary_path.read_text())
        legs = list(old.get("legs", []))
        for leg in legs:
            if "escapes" not in leg:
                path = args.out_dir / leg["file"]
                if path.exists():
                    with np.load(path) as episode:
                        leg["escapes"] = count_escapes(episode)
                else:
                    leg["escapes"] = 0
        start_idx = max([l["leg"] for l in legs], default=-1) + 1
        prev_elapsed = float(old.get("elapsed_s", 0.0))
        if legs:
            last = legs[-1]
            step_bump = 0.2 if last["reason"] in ("window_handoff", "time_limit") else 1.5
            station = float(last["s_max"]) + step_bump
        print(f"[stage3_eval] RESUMING from leg-{start_idx:04d}, station={station:.2f}m (prev {len(legs)} legs, {prev_elapsed:.1f}s)", flush=True)
    else:
        print(f"[stage3_eval] Loaded {total_poses} verified standing poses across 14 windows, finish={finish_s:.2f}m", flush=True)

    t0 = time.time()
    end_epoch = int(t0) + args.budget_s
    # v5 looped 9x at 717.9m: each respawn near the finish reused the same pose and reversed. Stop (unfinished)
    # once 3 consecutive legs fail to reach further than before.
    best_reach = station
    no_gain = 0

    for leg_idx in range(start_idx, args.max_legs):
        if time.time() >= end_epoch or station >= finish_s - 0.5:
            break
        if leg_idx == 0 and "fit-0.75" in catalog:
            slot = 0
            pose = dict(catalog["fit-0.75"])
            pose.setdefault("station_m", 0.75)
            placement = "fit-0.75"
        else:
            slot, pose = pick_slot_and_pose(station, banks)
            placement = f"win{slot:02d}_s{float(pose['station_m']):.1f}"
        placed_s = float(pose["station_m"])

        run_dir = args.runs_dir / f"leg-{leg_idx:04d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        pose_json = run_dir / "pose.json"
        pose_json.write_text(json.dumps(pose))

        cmd = [
            "bash", "/content/m3dgs/ops/instance_3dgs.sh",
            str(run_dir), "0", f"winpose:{slot}:{pose_json}", str(7000 + leg_idx),
            "dreamer", str(args.out_dir), str(args.max_steps_per_leg), str(end_epoch),
            f"--eval-full --anti-stuck {args.anti_stuck}",
        ]
        lt0 = time.time()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (run_dir / "ue.log").unlink(missing_ok=True)
        npz_path = args.out_dir / f"leg-{leg_idx:04d}.npz"
        if npz_path.exists():
            with np.load(npz_path) as d:
                s_arr = d["station"]
                reason = str(d["reason"])
                escapes = count_escapes(d)
            s_start, s_end, s_max = float(s_arr[0]), float(s_arr[-1]), float(np.max(s_arr))
            T = int(len(s_arr))
            is_handoff = (reason == "finish" and slot < 13 and s_max < finish_s - 0.5)
            if is_handoff:
                reason = "window_handoff"
            legs.append({
                "leg": leg_idx, "file": npz_path.name, "slot": slot, "placement": placement,
                "s_start": round(s_start, 2), "s_end": round(s_end, 2), "s_max": round(s_max, 2),
                "travel_m": round(s_max - s_start, 2), "steps": T, "reason": reason, "escapes": escapes,
                "wall_s": round(time.time() - lt0, 1),
            })
            write_summary(args.out_dir, finish_s, legs, prev_elapsed, t0)
            print(f"[EVAL leg-{leg_idx:04d} w{slot:02d}] s={s_start:.2f}->{s_end:.2f}m (max={s_max:.2f}m, +{s_max-s_start:.1f}m) T={T} reason={reason} dt={time.time()-lt0:.1f}s", flush=True)
            if s_max >= finish_s - 0.5 or (slot >= 13 and reason == "finish"):
                station = max(s_max, finish_s)
                break
            if s_max > best_reach + 0.5:
                best_reach, no_gain = s_max, 0
            else:
                no_gain += 1
                if no_gain >= 3:
                    print(f"[stage3_eval] STALLED: {no_gain} legs without passing {best_reach:.2f}m, stopping (unfinished)", flush=True)
                    break
            next_s = max(placed_s + 2.0, s_max + (0.2 if is_handoff else 1.5))
            if s_max < finish_s - 0.5 and next_s >= finish_s - 0.5:
                next_s = max(finish_s - 8.0, s_max - 3.0)
            station = next_s
        else:
            tail = (res.stdout or "").strip().splitlines()[-3:]
            print(f"[EVAL leg-{leg_idx:04d} w{slot:02d}] FAILED rc={res.returncode} tail={tail}", flush=True)
            station = max(placed_s + 2.5, station + 2.5)

    summary = write_summary(args.out_dir, finish_s, legs, prev_elapsed, t0)
    print("STAGE3_EVAL_SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "legs"}), flush=True)


if __name__ == "__main__":
    main()
