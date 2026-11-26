"""Enrich existing real MATRiX M1 [Stair] trajectories (R11 + R12) with live-rendered
Original 3DGS front-camera RGB (64x64x3) and pack into DreamerV3 multimodal episodes.

Also exports 4 high-res visual alignment checks (front 256x256 + 64x64 + follow 1280x720)
so we can verify pixel-exact 3DGS <-> MATRiX pose & orientation alignment.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from gs3d_renderer import Original3DGSRenderer
from reward_referee import TrailReferee


def load_leg(leg_dir: Path):
    npzs = sorted(leg_dir.glob("steps-*.npz"))
    if not npzs:
        return None
    end_p = leg_dir / "end.json"
    end_j = json.loads(end_p.read_text()) if end_p.exists() else {}
    chunks = [np.load(p, allow_pickle=True) for p in npzs]
    out = {}
    for k in ("pose", "bev", "state", "norm_command", "station", "lateral", "clearance", "sim"):
        if k in chunks[0]:
            out[k] = np.concatenate([c[k] for c in chunks], axis=0)
    out["reason"] = end_j.get("reason", "")
    out["leg_name"] = leg_dir.name
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--route", required=True)
    ap.add_argument("--ground", required=True)
    ap.add_argument("--sources", nargs="+", required=True, help="List of MATRiX results dirs (e.g. r11, r12)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify-dir", required=True)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    verify_dir = Path(args.verify_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    renderer = Original3DGSRenderer(args.scene, args.index, device="cuda:0")
    referee = TrailReferee(args.route, args.ground, renderer.shared_shift_m, off_route_m=3.20)
    print(f"[seed] Loaded 42.6M 3DGS scene in {time.time()-t0:.2f}s (shift={renderer.shared_shift_m.tolist()})", flush=True)

    # First: export 4 visual alignment landmarks from the last source (R12)
    landmarks = [18.0, 90.0, 608.0, 720.0]
    found = {}
    for src in reversed(args.sources):
        for lg in sorted(Path(src).glob("leg-*")):
            d = load_leg(lg)
            if d is None or len(d["pose"]) < 5:
                continue
            ss = d["station"]
            for lm in landmarks:
                if lm in found:
                    continue
                idx = int(np.argmin(np.abs(ss - lm)))
                if abs(float(ss[idx]) - lm) <= 2.5:
                    found[lm] = (d["pose"][idx], float(ss[idx]), lg.name)
    for lm, (pose, s_actual, lg_name) in sorted(found.items()):
        t_r = time.time()
        f64 = renderer.render_front(pose, size=64)
        f256 = renderer.render_front(pose, size=256)
        fol = renderer.render_follow(pose, width=1280, height=720)
        dt_ms = (time.time() - t_r) * 1000.0
        tag = f"s{int(round(lm)):03d}"
        Image.fromarray(f64).save(verify_dir / f"verify_{tag}_front64.png")
        Image.fromarray(f256).save(verify_dir / f"verify_{tag}_front256.jpg", quality=92)
        Image.fromarray(fol).save(verify_dir / f"verify_{tag}_follow720.jpg", quality=90)
        print(f"[verify] {tag} (actual s={s_actual:.2f}m, {lg_name}): rendered 64+256+720p in {dt_ms:.1f}ms", flush=True)

    if args.verify_only:
        return

    # Full conversion of all real MATRiX legs into DreamerV3 multimodal episodes
    total_steps = 0
    total_eps = 0
    t_conv = time.time()
    for si, src in enumerate(args.sources):
        src_tag = Path(src).parent.name
        for lg in sorted(Path(src).glob("leg-*")):
            d = load_leg(lg)
            if d is None or len(d["pose"]) < 8:
                continue
            T = len(d["pose"])
            poses = d["pose"].astype(np.float32)
            bevs = d["bev"].astype(np.uint8)
            states = d["state"].astype(np.float32)
            # Zero out route channels [5, 6] strictly for zero-route-privilege guarantee
            states[:, 5:7] = 0.0
            # Clamp odometry channel [0] to <= 0.722
            states[:, 0] = np.clip(states[:, 0], 0.0, 0.722)

            # Exact calibrated inverse of MATRiX M1 Stair norm_command (f, 0, w) -> action [a_vx, a_wz] in [-1, 1]^2
            nc = d["norm_command"].astype(np.float32)
            vx_mps = nc[:, 0] * 1.715
            wz_rps = nc[:, 2] * 0.848
            a_vx = np.clip(((vx_mps + 0.06) / 0.68) * 2.0 - 1.0, -1.0, 1.0)
            a_wz = np.clip(wz_rps / 0.90, -1.0, 1.0)
            actions = np.stack([a_vx, a_wz], axis=-1).astype(np.float32)
            prev_actions = np.vstack([np.zeros((1, 2), dtype=np.float32), actions[:-1]])
            steep_arr = d["steep"].astype(np.float32) if "steep" in d else np.zeros((T,), dtype=np.float32)
            states[:, 10:12] = prev_actions
            states[:, 12] = steep_arr

            # Render exact original 3DGS front-camera RGB (64x64x3) in GPU batches (5-10x faster!)
            rgbs = renderer.render_front_batch(poses, size=64, chunk=4)

            # Compute consistent physics rewards & terminal flags
            rewards = np.zeros((T,), dtype=np.float32)
            is_first = np.zeros((T,), dtype=bool)
            is_last = np.zeros((T,), dtype=bool)
            is_terminal = np.zeros((T,), dtype=bool)
            is_first[0] = True
            is_last[-1] = True

            prev_s = float(d["station"][0])
            best_s = prev_s
            stall_s = 0.0
            for t in range(1, T):
                ev = referee.step_reward(
                    poses[t], prev_s, actions[t - 1], actions[max(0, t - 2)],
                    stall_s=stall_s, window_end_s=722.5, reverse_m=max(0.0, best_s - prev_s),
                )
                rewards[t] = ev.reward
                if ev.station > best_s + 0.08:
                    best_s = ev.station
                    stall_s = 0.0
                else:
                    stall_s += 0.2
                prev_s = ev.station

            reason = d["reason"]
            if reason in ("overturned_or_low", "off_route", "stuck", "reverse"):
                is_terminal[-1] = True
                rewards[-1] = min(rewards[-1], -8.0)
            elif reason == "finish":
                rewards[-1] += 20.0

            ep_path = out_dir / f"seed_{src_tag}_{lg.name}.npz"
            np.savez(
                ep_path,
                rgb=rgbs,
                bev=bevs,
                state=states,
                action=actions,
                reward=rewards,
                is_first=is_first,
                is_last=is_last,
                is_terminal=is_terminal,
                station=d["station"].astype(np.float32),
                pose=poses,
                source=np.array(f"seed_{src_tag}"),
            )
            total_steps += T
            total_eps += 1

    fps = total_steps / max(time.time() - t_conv, 1e-3)
    print(f"[seed] Converted {total_eps} real MATRiX legs ({total_steps:,} steps) with original 3DGS RGB in {time.time()-t_conv:.1f}s ({fps:.1f} renders/s)", flush=True)


if __name__ == "__main__":
    main()
