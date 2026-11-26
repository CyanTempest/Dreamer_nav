"""Original Full-Resolution 3DGS CUDA Renderer (gsplat) aligned 1:1 to MATRiX M1 poses.

Coordinate convention:
  - MATRiX Odom pose: p_matrix (x, y, z) in shifted MuJoCo frame, q_xyzw = (qx, qy, qz, qw)
  - Original 3DGS world frame: p_3dgs = p_matrix + shared_shift_m
  - M1 body frame: +X forward, +Y left, +Z up
  - OpenCV camera frame (gsplat): +X right, +Y down, +Z forward
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from gsplat import rasterization


def quat_xyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q_xyzw]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def look_at_viewmat(cam_pos: np.ndarray, look_pos: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float32)) -> np.ndarray:
    """Build world-to-camera 4x4 matrix in OpenCV (+X right, +Y down, +Z forward) convention."""
    fwd = look_pos - cam_pos
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, up)
    rn = float(np.linalg.norm(right))
    if rn < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right = right / rn
    down = np.cross(fwd, right)
    # R_c2w columns = [right, down, fwd] -> R_w2c rows = [right, down, fwd]
    R_w2c = np.stack([right, down, fwd], axis=0).astype(np.float32)
    t_w2c = -(R_w2c @ cam_pos.astype(np.float32))
    V = np.eye(4, dtype=np.float32)
    V[:3, :3] = R_w2c
    V[:3, 3] = t_w2c
    return V


def front_cam_viewmat(
    pose_matrix: np.ndarray,
    shared_shift_m: np.ndarray,
    mount_body: Tuple[float, float, float] = (0.34, 0.0, 0.14),
    pitch_deg: float = -12.0,
) -> np.ndarray:
    """Build world-to-camera 4x4 matrix for M1 front-mounted RGB camera in 3DGS world frame."""
    p_world = np.asarray(pose_matrix[:3], dtype=np.float32) + shared_shift_m
    R_b2w = quat_xyzw_to_rotmat(pose_matrix[3:7])

    # Pitch rotation around body +Y (nose down when pitch_deg < 0 -> right-hand rule around +Y: positive pitches nose down!)
    # Wait: in +X fwd, +Y left, +Z up: rotating +X toward -Z is +pitch_down around +Y!
    # Check: R_y(a) @ [1,0,0] = [cos(a), 0, -sin(a)]. So for nose-down by 12 deg, a = +12 deg!
    a = math.radians(-pitch_deg)  # pitch_deg = -12 -> a = +12 deg -> z_fwd = -sin(12) < 0 (looking slightly down)
    ca, sa = math.cos(a), math.sin(a)
    R_pitch = np.array([
        [ca, 0.0, sa],
        [0.0, 1.0, 0.0],
        [-sa, 0.0, ca],
    ], dtype=np.float32)

    R_cam_body = R_b2w @ R_pitch
    cam_pos = p_world + R_b2w @ np.asarray(mount_body, dtype=np.float32)
    fwd = R_cam_body[:, 0]    # body +X -> cam +Z
    right = -R_cam_body[:, 1] # body -Y -> cam +X
    down = -R_cam_body[:, 2]  # body -Z -> cam +Y

    R_w2c = np.stack([right, down, fwd], axis=0).astype(np.float32)
    t_w2c = -(R_w2c @ cam_pos)
    V = np.eye(4, dtype=np.float32)
    V[:3, :3] = R_w2c
    V[:3, 3] = t_w2c
    return V


def intrinsics(width: int, height: int, fov_x_deg: float = 90.0) -> np.ndarray:
    fx = 0.5 * width / math.tan(0.5 * math.radians(fov_x_deg))
    fy = fx
    return np.array([
        [fx, 0.0, 0.5 * width],
        [0.0, fy, 0.5 * height],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


class Original3DGSRenderer:
    """Fast local-cache CUDA gsplat renderer over the full 42.6M-splat original 3DGS scene."""

    def __init__(
        self,
        scene_npz: str | Path,
        index_npz: str | Path,
        device: str = "cuda:0",
        radius_m: float = 30.0,
        refresh_move_m: float = 14.0,
        bg_rgb: Tuple[float, float, float] = (0.58, 0.72, 0.88),
    ):
        self.device = torch.device(device)
        self.radius_m = float(radius_m)
        self.refresh_move_m = float(refresh_move_m)
        self.bg = torch.tensor(bg_rgb, dtype=torch.float32, device=self.device).view(1, 3)

        idx = np.load(index_npz)
        self.cell_keys = idx["cell_keys"]
        self.cell_starts = idx["cell_starts"]
        self.cell_ends = idx["cell_ends"]
        self.shared_shift_m = idx["shared_shift_m"].astype(np.float32)
        self.key_to_range = {
            int(k): (int(s), int(e))
            for k, s, e in zip(self.cell_keys, self.cell_starts, self.cell_ends)
        }

        sp = Path(scene_npz)
        mmap_dir = sp.parent / "3dgs_mmap"
        if (mmap_dir / "means.npy").exists():
            self.means_cpu = np.load(mmap_dir / "means.npy", mmap_mode="r")
            self.quats_cpu = np.load(mmap_dir / "quats.npy", mmap_mode="r")
            self.scales_cpu = np.load(mmap_dir / "scales.npy", mmap_mode="r")
            self.rgba_cpu = np.load(mmap_dir / "rgba.npy", mmap_mode="r")
        else:
            d = np.load(sp)
            self.means_cpu = np.ascontiguousarray(d["means"], dtype=np.float32)
            self.quats_cpu = np.ascontiguousarray(d["quats"], dtype=np.float16)
            self.scales_cpu = np.ascontiguousarray(d["scales"], dtype=np.float16)
            self.rgba_cpu = np.ascontiguousarray(d["rgba"], dtype=np.uint8)

        self._cache_xy = None
        self._g_means = None
        self._g_quats = None
        self._g_scales = None
        self._g_opac = None
        self._g_colors = None

    def _ensure_local_cache(self, world_xy: np.ndarray):
        if self._cache_xy is not None and float(np.hypot(*(world_xy - self._cache_xy))) < self.refresh_move_m:
            return
        cx = int(math.floor((float(world_xy[0]) + 500.0) / 16.0))
        cy = int(math.floor((float(world_xy[1]) + 500.0) / 16.0))
        r_cells = int(math.ceil(self.radius_m / 16.0))
        ranges = []
        total = 0
        for dx in range(-r_cells, r_cells + 1):
            for dy in range(-r_cells, r_cells + 1):
                key = (cx + dx) * 10000 + (cy + dy)
                rg = self.key_to_range.get(key)
                if rg is not None:
                    ranges.append(rg)
                    total += rg[1] - rg[0]
        if total == 0:
            return
        # Allocate contiguous host slice and transfer once to GPU
        m = np.empty((total, 3), dtype=np.float32)
        q = np.empty((total, 4), dtype=np.float16)
        s = np.empty((total, 3), dtype=np.float16)
        c = np.empty((total, 4), dtype=np.uint8)
        pos = 0
        for st, ed in ranges:
            n = ed - st
            m[pos:pos + n] = self.means_cpu[st:ed]
            q[pos:pos + n] = self.quats_cpu[st:ed]
            s[pos:pos + n] = self.scales_cpu[st:ed]
            c[pos:pos + n] = self.rgba_cpu[st:ed]
            pos += n

        # Free previous GPU buffers first to keep peak VRAM low
        self._g_means = self._g_quats = self._g_scales = self._g_opac = self._g_colors = None
        self._g_means = torch.from_numpy(m).to(self.device, non_blocking=True)
        self._g_quats = torch.from_numpy(q).to(self.device, dtype=torch.float32, non_blocking=True)
        self._g_scales = torch.from_numpy(s).to(self.device, dtype=torch.float32, non_blocking=True)
        c_gpu = torch.from_numpy(c).to(self.device, non_blocking=True)
        self._g_colors = c_gpu[:, :3].float() / 255.0
        self._g_opac = c_gpu[:, 3].float() / 255.0
        self._cache_xy = world_xy.astype(np.float32).copy()

    @torch.no_grad()
    def render_view(self, viewmat: np.ndarray, width: int, height: int, fov_x_deg: float = 90.0, world_xy: np.ndarray | None = None) -> np.ndarray:
        if world_xy is None:
            R = viewmat[:3, :3]
            t = viewmat[:3, 3]
            world_xy = (-(R.T @ t))[:2]
        self._ensure_local_cache(world_xy)
        if self._g_means is None:
            return np.zeros((height, width, 3), dtype=np.uint8)
        V = torch.from_numpy(viewmat[None]).to(self.device, dtype=torch.float32)
        K = torch.from_numpy(intrinsics(width, height, fov_x_deg)[None]).to(self.device, dtype=torch.float32)
        renders, alphas, _ = rasterization(
            means=self._g_means,
            quats=self._g_quats,
            scales=self._g_scales,
            opacities=self._g_opac,
            colors=self._g_colors,
            viewmats=V,
            Ks=K,
            width=width,
            height=height,
            near_plane=0.12,
            far_plane=80.0,
            packed=True,
            rasterize_mode="classic",
        )
        comp = renders + (1.0 - alphas) * self.bg.view(1, 1, 1, 3)
        img = (comp[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
        return img

    def render_front(self, pose_matrix: np.ndarray, size: int = 64, fov_x_deg: float = 95.0, pitch_deg: float = -14.0) -> np.ndarray:
        p_world = np.asarray(pose_matrix[:3], dtype=np.float32) + self.shared_shift_m
        V = front_cam_viewmat(pose_matrix, self.shared_shift_m, pitch_deg=pitch_deg)
        return self.render_view(V, size, size, fov_x_deg=fov_x_deg, world_xy=p_world[:2])

    @torch.no_grad()
    def render_front_batch(self, poses_matrix: np.ndarray, size: int = 64, fov_x_deg: float = 95.0, pitch_deg: float = -14.0, chunk: int = 16) -> np.ndarray:
        N = len(poses_matrix)
        out = np.empty((N, size, size, 3), dtype=np.uint8)
        K1 = intrinsics(size, size, fov_x_deg)
        for s in range(0, N, chunk):
            sub = poses_matrix[s:s + chunk]
            mid_p = np.asarray(sub[len(sub) // 2, :3], dtype=np.float32) + self.shared_shift_m
            self._ensure_local_cache(mid_p[:2])
            Vs = np.stack([front_cam_viewmat(p, self.shared_shift_m, pitch_deg=pitch_deg) for p in sub], axis=0)
            C = len(sub)
            V = torch.from_numpy(Vs).to(self.device, dtype=torch.float32)
            K = torch.from_numpy(np.broadcast_to(K1[None], (C, 3, 3)).copy()).to(self.device, dtype=torch.float32)
            renders, alphas, _ = rasterization(
                means=self._g_means,
                quats=self._g_quats,
                scales=self._g_scales,
                opacities=self._g_opac,
                colors=self._g_colors,
                viewmats=V,
                Ks=K,
                width=size,
                height=size,
                near_plane=0.12,
                far_plane=80.0,
                packed=True,
                rasterize_mode="classic",
            )
            comp = renders + (1.0 - alphas) * self.bg.view(1, 1, 1, 3)
            out[s:s + C] = (comp.clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
        return out

    def render_follow(self, pose_matrix: np.ndarray, width: int = 1280, height: int = 720, fov_x_deg: float = 72.0) -> np.ndarray:
        p_world = np.asarray(pose_matrix[:3], dtype=np.float32) + self.shared_shift_m
        R = quat_xyzw_to_rotmat(pose_matrix[3:7])
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        c, s = math.cos(yaw), math.sin(yaw)
        cam_pos = p_world + np.array([-3.2 * c, -3.2 * s, 2.05], dtype=np.float32)
        look_pos = p_world + np.array([1.2 * c, 1.2 * s, 0.15], dtype=np.float32)
        V = look_at_viewmat(cam_pos, look_pos)
        return self.render_view(V, width, height, fov_x_deg=fov_x_deg, world_xy=p_world[:2])
