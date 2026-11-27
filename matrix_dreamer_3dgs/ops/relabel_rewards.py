"""Relabel offline replay episodes with the current referee (route + reward) so DreamerV3's reward head
does not keep learning an outdated reward.

Dense rewards are recomputed step by step exactly like matrix_3dgs_worker.py does online; the episode-end
reward is taken from the episode's ORIGINAL end reason (window ends are not stored in the npz), using the
current TERMINAL_REWARD values. station/lateral/clearance are rewritten against the new route.
Writes relabelled copies into --out-dir (originals are never modified).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from reward_referee import TERMINAL_REWARD, StallTracker, TrailReferee  # noqa: E402

SHIFT = np.array([-5.75609605, -15.03482884, -0.62920463], dtype=np.float64)


def relabel(d, referee: TrailReferee):
    pose = d["pose"].astype(np.float64)
    act = d["action"].astype(np.float32)
    T = len(pose)
    rew = np.zeros(T, np.float32)
    station = np.zeros(T, np.float32)
    lateral = np.zeros(T, np.float32)
    clearance = np.zeros(T, np.float32)

    s0, lat0, clr0, *_, herr0 = referee.locate(pose[0], _hint(referee, pose[0]))
    station[0], lateral[0], clearance[0] = s0, lat0, clr0
    prev_s = s0
    stall = StallTracker(s0, herr0)
    for t in range(1, T):
        prev_act = act[t - 1]
        prev_prev_act = act[t - 2] if t >= 2 else np.zeros_like(act[0])  # worker starts both at zeros
        # window_end far away and stall/reverse below their limits: only the dense part is wanted here
        ev = referee.step_reward(pose[t], prev_s, prev_act, prev_prev_act, min(stall.stall_s, 11.9), 1e9, 0.0)
        r = ev.reward - (TERMINAL_REWARD[ev.reason] if ev.reason else 0.0)
        stall.update(ev.station, ev.heading_err)
        prev_s = ev.station
        rew[t], station[t], lateral[t], clearance[t] = r, ev.station, ev.lateral, ev.clearance

    reason = str(d["reason"]) if "reason" in d.files else ""
    if bool(d["is_last"][-1]) and reason in TERMINAL_REWARD:
        rew[-1] += TERMINAL_REWARD[reason]
    return rew, station, lateral, clearance


def _hint(referee: TrailReferee, pose_matrix):
    """Global nearest station for the first pose (no previous station available)."""
    d = np.linalg.norm(referee.route_matrix - pose_matrix[:2], axis=1)
    return float(referee.s[int(np.argmin(d))])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--route", required=True)
    ap.add_argument("--ground", required=True)
    ap.add_argument("--in-dirs", nargs="+", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()
    referee = TrailReferee(args.route, args.ground, SHIFT)
    for src in args.in_dirs:
        dst = args.out_root / src.name
        dst.mkdir(parents=True, exist_ok=True)
        old_sum = new_sum = 0.0
        n = 0
        for fp in sorted(src.glob("*.npz")):
            with np.load(fp) as d:
                data = {k: d[k] for k in d.files}
                rew, station, lateral, clearance = relabel(d, referee)
            old_sum += float(np.sum(data["reward"]))
            new_sum += float(np.sum(rew))
            data["reward"] = rew
            data["station"] = station
            if "lateral" in data:
                data["lateral"] = lateral
            if "clearance" in data:
                data["clearance"] = clearance
            np.savez(dst / fp.name, **data)
            n += 1
        print(f"[relabel] {src} -> {dst}: {n} eps, mean return old {old_sum / max(n, 1):.1f} -> new {new_sum / max(n, 1):.1f}", flush=True)


if __name__ == "__main__":
    main()
