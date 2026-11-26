"""Zero-JAX Dual-Airy LiDAR BEV builder & onboard localization-free stagnation tracker.

Strictly matches the nav4 BEV contract (64x64, 0.125 m/cell, x in [-2.0, +6.0] m,
y in [-4.0, +4.0] m, 1.0 m disc plane-fit support_mask with 0.28 m riser check and
47 deg grade cap) so policies trained in MATRiX+3DGS transfer directly to Jetson Orin.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import convolve, maximum_filter, median_filter, minimum_filter


@dataclass
class BevMetrics:
    front_clearance_m: float
    rear_clearance_m: float
    left_open_score: float
    right_open_score: float
    front_steep_rise_m: float
    known_ratio: float


def load_lidar_extrinsics(calib_yaml: Optional[str]) -> Dict[str, np.ndarray]:
    """Load 4x4 homogeneous transforms from front/rear LiDAR to M1 base_link.

    Uses calibration_results.yaml when present; falls back to MATRiX official dual-Airy mounts.
    """
    # Default MATRiX official dual-Airy extrinsics (base_link frame, x forward, y left, z up)
    t_front = np.eye(4, dtype=np.float64)
    t_front[:3, 3] = [0.36615, 0.0, 0.48905]
    t_rear = np.eye(4, dtype=np.float64)
    t_rear[:3, :3] = np.diag([-1.0, -1.0, 1.0])
    t_rear[:3, 3] = [-0.35207, 0.016108, 0.50095]

    if not calib_yaml or not Path(calib_yaml).is_file():
        return {"front_lidar": t_front, "rear_lidar": t_rear}

    try:
        import yaml

        data = yaml.safe_load(Path(calib_yaml).read_text()) or {}
        ext = data.get("extrinsic_transforms", {})
        if "lidar_front_to_imu_front" in ext and "imu_front_to_base" in ext:
            lf_to_imu = np.asarray(ext["lidar_front_to_imu_front"], dtype=np.float64)
            imu_to_base = np.asarray(ext["imu_front_to_base"], dtype=np.float64)
            t_front = imu_to_base @ lf_to_imu
            if "lidar_back_to_lidar_front" in ext:
                lb_to_lf = np.asarray(ext["lidar_back_to_lidar_front"], dtype=np.float64)
                t_rear = t_front @ lb_to_lf
    except Exception:
        pass
    return {"front_lidar": t_front, "rear_lidar": t_rear}


def support_mask_numpy(
    height: np.ndarray,
    known: np.ndarray,
    obstacle: np.ndarray,
    res: float = 0.125,
    max_step: float = 0.28,
    max_grade_deg: float = 47.0,
    grade_baseline_m: float = 1.0,
    collision_height: float = 0.30,
) -> np.ndarray:
    """Exact NumPy/SciPy port of nav4/sensor.py support_mask (v8 M1 stair capability)."""
    h_in = np.where(known, height, 0.0).astype(np.float32)
    # 3x3 median over known samples (replace unknown neighbors with center height)
    p_h = np.pad(height, 1, mode="edge")
    p_k = np.pad(known, 1, mode="edge")
    n, m = height.shape
    neigh_h = []
    neigh_k = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nk = p_k[1 + di : 1 + di + n, 1 + dj : 1 + dj + m]
            nh = p_h[1 + di : 1 + di + n, 1 + dj : 1 + dj + m]
            neigh_k.append(nk)
            neigh_h.append(np.where(nk, nh, height))
    stack9 = np.stack([height] + neigh_h, axis=-1)
    h = np.partition(stack9, 4, axis=-1)[..., 4].astype(np.float32)

    # 8-neighbor and two-cell discontinuity step checks
    p_h2 = np.pad(h, 1, mode="edge")
    diffs = []
    idx = 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nh = p_h2[1 + di : 1 + di + n, 1 + dj : 1 + dj + m]
            diffs.append(np.where(neigh_k[idx] & known, nh - h, 0.0))
            idx += 1
    step = np.max(np.abs(np.stack(diffs, axis=0)), axis=0)
    # Catch riser spread across two cells: (+i,-i)=(6,1) and (+j,-j)=(4,3)
    for plus, minus in ((6, 1), (4, 3)):
        jump = np.where(
            known & neigh_k[plus] & neigh_k[minus],
            np.abs(diffs[plus] - diffs[minus]),
            0.0,
        )
        step = np.maximum(step, jump)

    # 1.0 m disc least-squares plane fit
    radius = grade_baseline_m * 0.5
    r = int(math.ceil(radius / res))
    u, v = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32) * res
    disc = (u * u + v * v <= radius * radius + 1e-9).astype(np.float32)
    kf = known.astype(np.float32)
    hz = np.where(known, h, 0.0).astype(np.float32)

    cnt = convolve(kf, disc, mode="constant", cval=0.0)
    sx = convolve(kf, u * disc, mode="constant", cval=0.0)
    sy = convolve(kf, v * disc, mode="constant", cval=0.0)
    sxx = convolve(kf, (u * u) * disc, mode="constant", cval=0.0)
    syy = convolve(kf, (v * v) * disc, mode="constant", cval=0.0)
    sxy = convolve(kf, (u * v) * disc, mode="constant", cval=0.0)
    sz = convolve(hz, disc, mode="constant", cval=0.0)
    sxz = convolve(hz, u * disc, mode="constant", cval=0.0)
    syz = convolve(hz, v * disc, mode="constant", cval=0.0)

    den = np.maximum(cnt, 1.0)
    xx = sxx - sx * sx / den
    yy = syy - sy * sy / den
    xy = sxy - sx * sy / den
    xz = sxz - sx * sz / den
    yz = syz - sy * sz / den
    det = xx * yy - xy * xy
    good = (cnt >= 3.0) & (det > 1e-6)
    safe_det = np.where(good, det, 1.0)
    gx = (yy * xz - xy * yz) / safe_det
    gy = (xx * yz - xy * xz) / safe_det
    grade = np.hypot(gx, gy)

    max_grade = math.tan(math.radians(max_grade_deg))
    eps = 1e-5
    return (
        known
        & good
        & (step <= max_step + eps)
        & (grade <= max_grade + eps)
        & (obstacle < collision_height)
    )


class DualAiryBevBuilder:
    """Real-time Dual-Airy LiDAR BEV rasterizer matching nav4 + MATRiX+3DGS."""

    def __init__(self, bev_cfg: dict, calib_yaml: Optional[str] = None):
        self.size = int(bev_cfg.get("size", 64))
        self.res = float(bev_cfg.get("res", 0.125))
        self.rear = float(bev_cfg.get("rear", 2.0))
        self.max_range = float(bev_cfg.get("max_range", 10.0))
        self.min_range = float(bev_cfg.get("min_range", 0.30))
        self.scale = np.asarray(bev_cfg.get("scale", [0.25, 0.5, 1.0, 1.0, 1.0, 1.0]), dtype=np.float32)
        self.offset = np.asarray(bev_cfg.get("offset", [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float32)
        self.terrain = bev_cfg.get("terrain", {})
        self.extrinsics = load_lidar_extrinsics(calib_yaml)

        # Short-term ego-aligned temporal persistence (for single-scan sparsity fill)
        self.mem_low = np.zeros((self.size, self.size), dtype=np.float32)
        self.mem_high = np.zeros((self.size, self.size), dtype=np.float32)
        self.mem_seen = np.full((self.size, self.size), -1e9, dtype=np.float64)
        self.mem_seconds = float(bev_cfg.get("memory_seconds", 8.0))

        # Precompute cell centers in base_link frame
        i = np.arange(self.size, dtype=np.float32)
        j = np.arange(self.size, dtype=np.float32)
        self.cell_x, self.cell_y = np.meshgrid(
            -self.rear + (i + 0.5) * self.res,
            -self.size * self.res * 0.5 + (j + 0.5) * self.res,
            indexing="ij",
        )

    def reset(self) -> None:
        self.mem_low.fill(0.0)
        self.mem_high.fill(0.0)
        self.mem_seen.fill(-1e9)

    def transform_cloud(self, xyz: np.ndarray, sensor_name: str, already_in_base: bool = False) -> np.ndarray:
        if xyz is None or len(xyz) == 0:
            return np.empty((0, 3), dtype=np.float32)
        pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
        valid = np.isfinite(pts).all(axis=1)
        pts = pts[valid]
        if len(pts) == 0:
            return pts
        r2 = np.sum(pts * pts, axis=1)
        pts = pts[(r2 >= self.min_range * self.min_range) & (r2 <= self.max_range * self.max_range)]
        if len(pts) == 0 or already_in_base:
            return pts
        tf = self.extrinsics.get(sensor_name)
        if tf is None:
            return pts
        rot = tf[:3, :3].astype(np.float32)
        trans = tf[:3, 3].astype(np.float32)
        return pts @ rot.T + trans

    def build(
        self,
        front_xyz: Optional[np.ndarray],
        rear_xyz: Optional[np.ndarray] = None,
        now_s: float = 0.0,
        already_in_base: bool = False,
        base_height_z: float = 0.42,
    ) -> Tuple[np.ndarray, np.ndarray, BevMetrics]:
        """Rasterize dual-Airy clouds into (bev_geo[64,64,3], bev_aux[64,64,3], metrics)."""
        clouds = []
        if front_xyz is not None and len(front_xyz) > 0:
            clouds.append(self.transform_cloud(front_xyz, "front_lidar", already_in_base))
        if rear_xyz is not None and len(rear_xyz) > 0:
            clouds.append(self.transform_cloud(rear_xyz, "rear_lidar", already_in_base))
        pts = np.vstack(clouds) if clouds else np.empty((0, 3), dtype=np.float32)

        # Robot-local grid indices
        half_w = self.size * self.res * 0.5
        ix = np.floor((pts[:, 0] + self.rear) / self.res).astype(np.int32)
        iy = np.floor((pts[:, 1] + half_w) / self.res).astype(np.int32)
        in_bounds = (ix >= 0) & (ix < self.size) & (iy >= 0) & (iy < self.size)
        ix, iy, z = ix[in_bounds], iy[in_bounds], pts[in_bounds, 2]

        low = np.full((self.size, self.size), np.inf, dtype=np.float32)
        high = np.full((self.size, self.size), -np.inf, dtype=np.float32)
        if len(ix) > 0:
            flat = ix * self.size + iy
            low_flat = low.reshape(-1)
            high_flat = high.reshape(-1)
            np.minimum.at(low_flat, flat, z)
            np.maximum.at(high_flat, flat, z)

        hit = np.isfinite(low)
        # Update short-term persistence
        if np.any(hit):
            self.mem_low[hit] = low[hit]
            self.mem_high[hit] = high[hit]
            self.mem_seen[hit] = now_s

        age_s = np.where(self.mem_seen > -1e8, np.maximum(0.0, now_s - self.mem_seen), self.mem_seconds + 1.0)
        known = age_s <= self.mem_seconds
        age_norm = np.where(known, np.clip(age_s / max(self.mem_seconds, 1e-3), 0.0, 1.0), 1.0).astype(np.float32)

        # Morphological ground opening (5x5 min then max, matching nav4 ground_opening=5)
        raw_low = np.where(known, self.mem_low, 0.0).astype(np.float32)
        ground_rel = maximum_filter(minimum_filter(raw_low, size=5, mode="nearest"), size=5, mode="nearest")
        # Shift so ground directly under the robot is ~0.0 (matching base-relative nav4 height)
        ground_rel = np.where(known, ground_rel + base_height_z, 0.0).astype(np.float32)
        obstacle = np.where(known, np.maximum(0.0, self.mem_high - self.mem_low), 0.0).astype(np.float32)

        sup = support_mask_numpy(
            ground_rel,
            known,
            obstacle,
            res=self.res,
            max_step=float(self.terrain.get("max_step", 0.28)),
            max_grade_deg=float(self.terrain.get("max_grade_deg", 47.0)),
            grade_baseline_m=float(self.terrain.get("grade_baseline_m", 1.0)),
            collision_height=float(self.terrain.get("collision_height", 0.30)),
        )

        # Channel 4 is STRICTLY zero (zero route privilege!)
        bev6 = np.stack(
            [
                ground_rel,
                obstacle,
                sup.astype(np.float32),
                (~known).astype(np.float32),
                np.zeros_like(ground_rel, dtype=np.float32),
                age_norm,
            ],
            axis=-1,
        )
        encoded = (np.clip(bev6 * self.scale + self.offset, 0.0, 1.0) * 255.0).astype(np.uint8)
        bev_geo = encoded[..., :3]
        bev_aux = encoded[..., 3:]

        metrics = self._compute_metrics(ground_rel, obstacle, known, sup)
        return bev_geo, bev_aux, metrics

    def _compute_metrics(
        self,
        height: np.ndarray,
        obstacle: np.ndarray,
        known: np.ndarray,
        sup: np.ndarray,
    ) -> BevMetrics:
        coll_h = float(self.terrain.get("collision_height", 0.30))
        blocked = known & ((obstacle >= coll_h) | (~sup))

        # Forward corridor clearance (x in [0.35, 3.5], |y| <= 0.38 m)
        fwd_mask = (self.cell_x >= 0.35) & (self.cell_x <= 3.5) & (np.abs(self.cell_y) <= 0.38)
        fwd_hits = fwd_mask & blocked
        front_clearance = float(np.min(self.cell_x[fwd_hits])) if np.any(fwd_hits) else 3.5

        # Rear corridor clearance for safe reverse escape (x in [-1.8, -0.35], |y| <= 0.38 m)
        rear_mask = (self.cell_x <= -0.35) & (self.cell_x >= -1.8) & (np.abs(self.cell_y) <= 0.38)
        rear_hits = rear_mask & blocked
        rear_clearance = float(np.min(-self.cell_x[rear_hits])) if np.any(rear_hits) else 1.8

        # Left vs right openness score in [0.4, 3.0] m ahead (used by anti-stuck escape & fallback)
        left_zone = (self.cell_x >= 0.4) & (self.cell_x <= 3.0) & (self.cell_y >= 0.15) & (self.cell_y <= 2.2)
        right_zone = (self.cell_x >= 0.4) & (self.cell_x <= 3.0) & (self.cell_y <= -0.15) & (self.cell_y >= -2.2)
        left_open = float(np.mean(sup[left_zone])) if np.any(left_zone) else 0.0
        right_open = float(np.mean(sup[right_zone])) if np.any(right_zone) else 0.0

        # Fore-aft terrain rise probe over 1.0 m (matching nav4 steep_probe=0.5)
        near_front = (self.cell_x >= 0.25) & (self.cell_x <= 1.25) & (np.abs(self.cell_y) <= 0.35) & known
        under = (self.cell_x >= -0.35) & (self.cell_x <= 0.25) & (np.abs(self.cell_y) <= 0.35) & known
        if np.any(near_front) and np.any(under):
            front_rise = float(abs(np.median(height[near_front]) - np.median(height[under])))
        else:
            front_rise = 0.0

        return BevMetrics(
            front_clearance_m=front_clearance,
            rear_clearance_m=rear_clearance,
            left_open_score=left_open,
            right_open_score=right_open,
            front_steep_rise_m=front_rise,
            known_ratio=float(np.mean(known)),
        )


class OnboardStagnationTracker:
    """Localization-free stagnation clock inspired by zxj_v015 stagnation_observation.py.

    Tracks local planar displacement using onboard odometry / integrated body speed
    without requiring any global route or map coordinates.
    """

    def __init__(
        self,
        progress_threshold_m: float = 0.12,
        scale_s: float = 10.0,
        clip_s: float = 20.0,
    ):
        self.progress_threshold_m = float(progress_threshold_m)
        self.scale_s = float(scale_s)
        self.clip_s = float(clip_s)
        self.anchor_xy: Optional[np.ndarray] = None
        self.last_progress_t: Optional[float] = None
        self.cum_dist_m: float = 0.0

    def reset(self) -> None:
        self.anchor_xy = None
        self.last_progress_t = None
        self.cum_dist_m = 0.0

    def update(self, now_s: float, odom_xy: Optional[np.ndarray] = None, body_vx: float = 0.0, dt: float = 0.2) -> Tuple[float, float]:
        """Return (stagnation_seconds, normalized_feature_in_[0, clip/scale])."""
        if self.last_progress_t is None:
            self.last_progress_t = now_s
            if odom_xy is not None and np.isfinite(odom_xy).all():
                self.anchor_xy = np.asarray(odom_xy[:2], dtype=np.float64).copy()
            return 0.0, 0.0

        moved = False
        if odom_xy is not None and np.isfinite(odom_xy).all():
            xy = np.asarray(odom_xy[:2], dtype=np.float64)
            if self.anchor_xy is None:
                self.anchor_xy = xy.copy()
            else:
                disp = float(np.linalg.norm(xy - self.anchor_xy))
                if disp >= self.progress_threshold_m:
                    self.anchor_xy = xy.copy()
                    self.last_progress_t = now_s
                    moved = True
        else:
            # Fallback when odom is unavailable: integrate reported forward body speed
            self.cum_dist_m += abs(float(body_vx)) * max(0.0, float(dt))
            if self.cum_dist_m >= self.progress_threshold_m:
                self.cum_dist_m = 0.0
                self.last_progress_t = now_s
                moved = True

        stagnation_s = 0.0 if moved else max(0.0, now_s - self.last_progress_t)
        feature = float(np.clip(stagnation_s, 0.0, self.clip_s) / max(self.scale_s, 1e-6))
        return stagnation_s, feature
