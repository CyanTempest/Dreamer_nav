"""Render photorealistic 1280x720 Original 3DGS third-person rollout video from recorded
MATRiX M1 [Stair] + DreamerV3 episodes, with live 3DGS front-cam PiP + Dual-Airy BEV PiP + HUD.
"""
from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gs3d_renderer import Original3DGSRenderer, look_at_viewmat, intrinsics, quat_xyzw_to_rotmat


def colorize_bev(bev: np.ndarray) -> np.ndarray:
    """Colorize 6-ch uint8 BEV (64x64x6) into crisp RGB: emerald walkable, red obstacle, dark unknown."""
    known = bev[:, :, 2] > 64
    obs = bev[:, :, 1].astype(np.float32) / 255.0
    img = np.full((64, 64, 3), (24, 34, 48), dtype=np.uint8)
    walk = known & (obs < 0.22)
    mid = known & (obs >= 0.22) & (obs < 0.45)
    blk = known & (obs >= 0.45)
    img[walk] = (46, 204, 146)
    img[mid] = (245, 166, 35)
    img[blk] = (232, 72, 72)
    img = img[::-1].copy()
    img[30:35, 30:34] = (255, 255, 255)
    return img


def project_m1_box(draw: ImageDraw.ImageDraw, pose: np.ndarray, shift: np.ndarray, V: np.ndarray, K: np.ndarray):
    """Project a clean 3D M1 chassis + heading arrow onto the photorealistic 3DGS follow-cam frame."""
    p_w = pose[:3].astype(np.float32) + shift
    R = quat_xyzw_to_rotmat(pose[3:7])
    hx, hy, hz = 0.35, 0.22, 0.17
    pts_b = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        [0.0, 0.0, 0.0], [hx + 0.42, 0.0, 0.0],
    ], dtype=np.float32)
    pts_w = p_w[None, :] + (pts_b @ R.T)
    pts_c = (pts_w @ V[:3, :3].T) + V[:3, 3][None, :]
    if np.any(pts_c[:, 2] <= 0.1):
        return
    uv = (pts_c @ K.T)
    uv = uv[:, :2] / uv[:, 2:3]
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for i, j in edges:
        draw.line([(float(uv[i,0]), float(uv[i,1])), (float(uv[j,0]), float(uv[j,1]))], fill=(52, 211, 153), width=3)
    draw.line([(float(uv[8,0]), float(uv[8,1])), (float(uv[9,0]), float(uv[9,1]))], fill=(250, 204, 21), width=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--keyframes-dir", default="")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()

    renderer = Original3DGSRenderer(args.scene, args.index, device="cuda:0", radius_m=28.0)
    K = intrinsics(args.width, args.height, 74.0)

    # Pre-count frames to place 4 evenly-spaced high-res keyframes
    ep_data = []
    total_expected = 0
    for ep_path in args.episodes:
        d = np.load(ep_path, allow_pickle=False)
        n = len(range(0, len(d["pose"]), args.stride))
        ep_data.append((ep_path, d))
        total_expected += n
    kf_targets = {}
    if args.keyframes_dir and total_expected >= 4:
        kf_dir = Path(args.keyframes_dir)
        kf_dir.mkdir(parents=True, exist_ok=True)
        names = ["key_01_start.jpg", "key_02_climb.jpg", "key_03_mid.jpg", "key_04_end.jpg"]
        fracs = [0.05, 0.35, 0.65, 0.94]
        for nm, fr in zip(names, fracs):
            kf_targets[int(fr * (total_expected - 1))] = kf_dir / nm

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{args.width}x{args.height}", "-r", str(args.fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-profile:v", "main", "-pix_fmt", "yuv420p",
        "-crf", "22", "-movflags", "+faststart", "-an", args.out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    total_frames = 0
    for ep_idx, (ep_path, d) in enumerate(ep_data):
        poses = d["pose"]
        rgbs = d["rgb"]
        bevs = d["bev"]
        stations = d["station"]
        actions = d["action"]
        T = len(poses)
        sm_yaw = None
        for t in range(0, T, args.stride):
            pose = poses[t]
            p_w = pose[:3].astype(np.float32) + renderer.shared_shift_m
            R = quat_xyzw_to_rotmat(pose[3:7])
            yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            if sm_yaw is None:
                sm_yaw = yaw
            else:
                diff = math.remainder(yaw - sm_yaw, 2.0 * math.pi)
                sm_yaw = sm_yaw + 0.25 * diff
            c, s = math.cos(sm_yaw), math.sin(sm_yaw)
            # Clear roadside foliage while keeping full stone-stair vista
            cam_pos = p_w + np.array([-1.95 * c, -1.95 * s, 1.18], dtype=np.float32)
            look_pos = p_w + np.array([3.0 * c, 3.0 * s, -0.05], dtype=np.float32)
            V = look_at_viewmat(cam_pos, look_pos)
            frame = renderer.render_view(V, args.width, args.height, fov_x_deg=74.0, world_xy=p_w[:2])
            im = Image.fromarray(frame)
            draw = ImageDraw.Draw(im, "RGBA")

            project_m1_box(draw, pose, renderer.shared_shift_m, V, K)

            if "nav_cmd" in d:
                vx_cmd = float(d["nav_cmd"][t, 0]) * 1.715
                wz_cmd = float(d["nav_cmd"][t, 2]) * 0.848
            else:
                vx_cmd = ((float(actions[t, 0]) + 1.0) * 0.5) * 0.62 - 0.04
                wz_cmd = float(actions[t, 1]) * 0.90
            hud = f"M1 Official [STAIR] · DreamerV3 (Orig 3DGS+LiDAR)   {float(stations[t]):.1f}/721.8m   vx={vx_cmd:.2f}  wz={wz_cmd:+.2f}  Leg {ep_idx+1}"
            draw.rounded_rectangle([16, 14, 938, 54], radius=8, fill=(10, 18, 30, 205))
            draw.text((28, 22), hud, fill=(240, 248, 255, 255), font=font)

            pip = 144
            x_bev = args.width - pip - 16
            x_rgb = x_bev - pip - 12
            y_pip = 14
            draw.rectangle([x_rgb - 4, y_pip - 4, args.width - 12, y_pip + pip + 24], fill=(10, 18, 30, 210))
            im.paste(Image.fromarray(rgbs[t]).resize((pip, pip), Image.NEAREST), (x_rgb, y_pip))
            im.paste(Image.fromarray(colorize_bev(bevs[t])).resize((pip, pip), Image.NEAREST), (x_bev, y_pip))
            draw.text((x_rgb + 8, y_pip + pip + 4), "3DGS Front RGB", fill=(220, 235, 250, 255), font=font_sm)
            draw.text((x_bev + 10, y_pip + pip + 4), "Dual-Airy BEV", fill=(220, 235, 250, 255), font=font_sm)

            if total_frames in kf_targets:
                im.save(kf_targets[total_frames], quality=92)
            proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
            total_frames += 1
            if total_frames % 150 == 0:
                print(f"[video] rendered {total_frames}/{total_expected} frames...", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"[video] Wrote {args.out_mp4} ({total_frames} frames @ {args.fps} fps)", flush=True)


if __name__ == "__main__":
    main()
