"""v3 anti-stuck reward shaping, failure-zone curriculum, Sim2Real DR, and ZXJ-style recovery weighting.

Designed to plug directly into our real-MATRiX v1.1.2 + Original 42.6M 3DGS DreamerV3 training loop
on Colab L4/A100 while maintaining strict zero route privilege (state[5:7] = 0, vy = 0).
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def sample_v3_curriculum_spawn(
    rng: np.random.Generator,
    cfg: dict,
    course_length_m: float = 721.83,
) -> Dict[str, float]:
    """Sample a training spawn station with 55% focus on v2 failure zones + yaw/lateral perturbations."""
    cur = cfg["curriculum_failure_zones"]
    zones = cur["zones_m"]
    if rng.random() < float(cur.get("failure_zone_prob", 0.55)):
        weights = np.asarray([z["weight"] for z in zones], dtype=np.float64)
        weights /= np.sum(weights)
        zone = zones[int(rng.choice(len(zones), p=weights))]
        s_m = float(rng.uniform(zone["start"], zone["end"]))
        tag = zone["name"]
    else:
        s_m = float(rng.uniform(0.6, course_length_m - 2.0))
        tag = "uniform_course"

    yaw_jitter_rad = float(np.deg2rad(rng.uniform(-cur["yaw_jitter_deg"], cur["yaw_jitter_deg"])))
    lat_jitter_m = float(rng.uniform(-cur["lateral_jitter_m"], cur["lateral_jitter_m"]))
    return {"s_m": s_m, "yaw_jitter_rad": yaw_jitter_rad, "lateral_jitter_m": lat_jitter_m, "zone": tag}


def compute_v3_reward(
    delta_s_m: float,
    heading_cos: float,
    stagnation_s: float,
    vx_cmd: float,
    front_clearance_m: float,
    roll: float,
    pitch: float,
    action_delta_norm: float,
    terminated_reason: str,
    cfg: dict,
) -> float:
    """Reward shaping specifically targeting zero-stuck, zero-reverse, zero-flip, and finish crossing."""
    rw = cfg["reward_v3"]
    r = float(rw["progress_weight"]) * float(delta_s_m)
    r += float(rw["heading_align_weight"]) * float(np.clip(heading_cos, -1.0, 1.0))

    # Progressive anti-stuck penalty after grace window (encourages decisive escape before deadlock)
    grace = float(rw["stagnation_grace_s"])
    if stagnation_s > grace:
        r -= float(rw["stagnation_penalty_per_s"]) * min(10.0, stagnation_s - grace)

    # Smart reverse shaping: reward reversing only when blocked/stagnant; penalize reversing in open space
    if vx_cmd < -0.04:
        if front_clearance_m < 0.65 or stagnation_s > 2.5:
            r += float(rw["blocked_reverse_bonus"])
        else:
            r -= float(rw["open_space_reverse_penalty"]) * abs(vx_cmd)

    # Steep attitude + overspeed stability penalty (from v2)
    tilt = max(abs(roll), abs(pitch))
    if tilt > 0.16:
        r -= float(rw["attitude_penalty_weight"]) * (tilt - 0.16)
        if vx_cmd > 0.30:
            r -= float(rw["steep_overspeed_penalty"]) * (vx_cmd - 0.30)

    r -= float(rw["action_smooth_weight"]) * float(action_delta_norm)

    if terminated_reason == "finished":
        r += float(rw["finish_bonus"])
    elif terminated_reason == "overturned_or_low":
        r += float(rw["terminal_flip_penalty"])
    elif terminated_reason == "off_route":
        r += float(rw["terminal_offroute_penalty"])
    elif terminated_reason == "stuck":
        r += float(rw["terminal_stuck_penalty"])
    return float(r)


def apply_sim2real_domain_randomization(
    rgb: np.ndarray,
    bev_geo: np.ndarray,
    bev_aux: np.ndarray,
    state13: np.ndarray,
    rng: np.random.Generator,
    cfg: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply ZXJ-inspired sensor noise, patch dropout, RGB exposure jitter, and IMU bias DR."""
    dr = cfg["domain_randomization"]

    # 1. RGB exposure, contrast, and 8x8 cutout
    rgb_f = rgb.astype(np.float32)
    alpha = 1.0 + float(rng.uniform(-dr["rgb_contrast_jitter"], dr["rgb_contrast_jitter"]))
    beta = float(rng.uniform(-dr["rgb_brightness_jitter"], dr["rgb_brightness_jitter"])) * 255.0
    rgb_f = np.clip((rgb_f - 127.5) * alpha + 127.5 + beta, 0.0, 255.0)
    if rng.random() < float(dr["rgb_cutout_prob"]):
        ps = int(dr["rgb_cutout_size"])
        h, w = rgb_f.shape[:2]
        y0 = int(rng.integers(0, max(1, h - ps)))
        x0 = int(rng.integers(0, max(1, w - ps)))
        rgb_f[y0 : y0 + ps, x0 : x0 + ps] = 0.0
    rgb_out = rgb_f.astype(np.uint8)

    # 2. BEV height noise + random pixel dropout + 6x6 blind patch dropout (ZXJ DepthNoise style)
    geo_out = bev_geo.copy()
    aux_out = bev_aux.copy()
    h_noise = rng.normal(0.0, float(dr["bev_height_noise_std"]) * 0.25 * 255.0, size=geo_out.shape[:2])
    geo_out[..., 0] = np.clip(geo_out[..., 0].astype(np.float32) + h_noise, 0.0, 255.0).astype(np.uint8)

    drop_mask = rng.random(geo_out.shape[:2]) < float(dr["bev_dropout_prob"])
    if rng.random() < float(dr["bev_patch_dropout_prob"]):
        ps = int(dr["bev_patch_size"])
        h, w = geo_out.shape[:2]
        y0 = int(rng.integers(0, max(1, h - ps)))
        x0 = int(rng.integers(0, max(1, w - ps)))
        drop_mask[y0 : y0 + ps, x0 : x0 + ps] = True
    geo_out[drop_mask] = 0
    aux_out[drop_mask, 0] = 255  # mark unknown
    aux_out[..., 1] = 0  # strictly keep zero route channel

    # 3. IMU roll/pitch bias perturbation + strict zero on state[5:7]
    st_out = state13.astype(np.float32).copy()
    bias = float(dr["imu_bias_rad"])
    st_out[3] += float(rng.uniform(-bias, bias))
    st_out[4] += float(rng.uniform(-bias, bias))
    st_out[5:7] = 0.0
    return rgb_out, geo_out, aux_out, st_out


def recovery_onset_weights(
    actions: np.ndarray,
    is_first: np.ndarray,
    is_last: np.ndarray,
    burnin: int = 8,
    recovery_weight: float = 6.0,
    recovery_onset_weight: float = 8.0,
) -> np.ndarray:
    """Port of zxj_v015 recorded_reset + recovery_onset transition weighting (NumPy/JAX-ready).

    Preserves supervision on episode-start frames (never dropping start-plaza transitions to burn-in)
    and upweights reverse/recovery transitions and their onset frames.
    """
    t_len = actions.shape[1]
    valid = (~is_last[:, :-1]) & (~is_first[:, 1:])
    known_context = np.cumsum(is_first[:, :-1].astype(np.int32), axis=1) > 0
    time_idx = np.arange(t_len - 1)[None, :]
    mask = valid & ((time_idx >= burnin) | known_context)

    cur_vx = actions[:, :-1, 0]
    next_vx = actions[:, 1:, 0]
    is_recovery = (next_vx < -0.05) | (np.abs(actions[:, 1:, 1]) > 0.70)
    is_onset = (next_vx < -0.05) & (cur_vx >= -0.05)

    weights = np.where(mask, np.where(is_recovery, recovery_weight, 1.0), 0.0)
    weights = weights * np.where(is_onset & mask, recovery_onset_weight, 1.0)
    return weights.astype(np.float32)
