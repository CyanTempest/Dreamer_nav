"""Referee-only progress, safety, and termination evaluation (NEVER passed to policy!)."""
from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


def quat_xyzw_to_rpy(q_xyzw):
    x, y, z, w = [float(v) for v in q_xyzw]
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


@dataclass
class StepEval:
    station: float
    lateral: float
    clearance: float
    roll: float
    pitch: float
    yaw: float
    heading_err: float
    reward: float
    done: bool
    terminal: bool
    reason: str


class TrailReferee:
    def __init__(self, route_npz: str, ground_npy: str, shared_shift_m: np.ndarray, off_route_m: float = 3.20):
        r = np.load(route_npz)
        self.s = r["s"].astype(np.float64)
        self.route_world = r["route"][:, :2].astype(np.float64)
        self.width = r["width"].astype(np.float64)
        self.shift = np.asarray(shared_shift_m, dtype=np.float64)
        self.route_matrix = self.route_world - self.shift[:2]
        self.ground = np.load(ground_npy)
        self.off_route_m = float(off_route_m)
        self.finish_s = float(self.s[-1])

    def locate(self, pose_matrix: np.ndarray, prev_s: float):
        lo = max(0, int(np.searchsorted(self.s, prev_s - 6.0)))
        hi = min(len(self.s) - 1, int(np.searchsorted(self.s, prev_s + 8.0)))
        seg = self.route_matrix[lo:hi + 1]
        if len(seg) < 2:
            seg = self.route_matrix[max(0, lo - 1):min(len(self.route_matrix), lo + 2)]
        dif = np.diff(seg, axis=0)
        p = np.asarray(pose_matrix[:2], dtype=np.float64)
        t = np.clip(((p - seg[:-1]) * dif).sum(1) / np.maximum((dif * dif).sum(1), 1e-12), 0.0, 1.0)
        delta = p - (seg[:-1] + t[:, None] * dif)
        idx = int(np.argmin((delta * delta).sum(1)))
        s_val = float(self.s[lo + idx] + t[idx] * (self.s[lo + idx + 1] - self.s[lo + idx]))
        unit = dif[idx] / max(float(np.linalg.norm(dif[idx])), 1e-12)
        lat = float(delta[idx] @ np.array([-unit[1], unit[0]]))
        width = float(self.width[min(lo + idx, len(self.width) - 1)])

        g = self.ground
        k = int(np.clip(np.searchsorted(g[:, 0, 0], s_val), 0, len(g) - 1))
        if k > 0 and abs(g[k - 1, 0, 0] - s_val) < abs(g[k, 0, 0] - s_val):
            k -= 1
        j = int(np.argmin(np.abs(g[k, :, 1] - lat)))
        ground_z_matrix = float(g[k, j, -1] - self.shift[2])
        clearance = float(pose_matrix[2] - ground_z_matrix)

        roll, pitch, yaw = quat_xyzw_to_rpy(pose_matrix[3:7])
        # Lookahead tangent 2.0m ahead
        gx = float(np.interp(s_val + 2.0, self.s, self.route_matrix[:, 0]))
        gy = float(np.interp(s_val + 2.0, self.s, self.route_matrix[:, 1]))
        target_yaw = math.atan2(gy - p[1], gx - p[0])
        heading_err = math.remainder(target_yaw - yaw, 2.0 * math.pi)
        return s_val, lat, clearance, width, roll, pitch, yaw, heading_err

    def step_reward(
        self,
        pose_matrix: np.ndarray,
        prev_s: float,
        action: np.ndarray,
        prev_action: np.ndarray,
        stall_s: float,
        window_end_s: float,
        reverse_m: float = 0.0,
    ) -> StepEval:
        s_val, lat, clr, width, roll, pitch, yaw, herr = self.locate(pose_matrix, prev_s)
        ds = float(np.clip(s_val - prev_s, -0.5, 0.6))

        # Dense, bounded v3.1 navigation reward:
        #   - forward progress + heading alignment + centering + clearance + attitude/steep stability (v2)
        #   - bounded progressive stagnation penalty after 3.0s (max -0.24/step, total ~-15 on stuck so DreamerV3 retnorm stays stable)
        #   - explicit stall-breakout recovery bonus when regaining forward motion
        #   - dense anti-reverse heading penalty (kills 180-deg U-turns before reverse limit triggers)
        a0 = float(np.clip(action[0], -1.0, 1.0))
        vx_est = ((a0 + 1.0) * 0.5) * 0.58
        cos_h = math.cos(herr)
        rew = 3.2 * ds + 0.22 * cos_h
        if cos_h < 0.1:
            rew -= 0.55 * (0.1 - cos_h)
        if stall_s > 3.0:
            rew -= 0.08 * min(3.0, stall_s - 3.0)
        if stall_s > 1.5 and ds > 0.02:
            rew += 0.40 * ds
        rew -= 0.30 * max(0.0, abs(lat) - 0.30)
        rew -= 0.80 * max(0.0, 0.35 - clr)
        rew -= 0.28 * (roll * roll + max(0.0, abs(pitch) - 0.22) ** 2)
        if abs(pitch) > 0.14 and vx_est > 0.30:
            rew -= 0.40 * (vx_est - 0.30)
        rew -= 0.05 * float(np.sum((action - prev_action) ** 2))

        done = False
        terminal = False
        reason = ""
        fence = max(width * 0.5 + 1.8, self.off_route_m)

        if s_val >= min(window_end_s, self.finish_s) - 0.15:
            rew += 25.0
            done = True
            terminal = False  # successful goal reached
            reason = "finish"
        elif clr < 0.24 or abs(roll) > 1.05 or abs(pitch) > 1.05:
            rew -= 10.0
            done = True
            terminal = True
            reason = "overturned_or_low"
        elif abs(lat) > fence:
            rew -= 8.0
            done = True
            terminal = True
            reason = "off_route"
        elif stall_s >= 12.0:
            rew -= 8.0
            done = True
            terminal = True
            reason = "stuck"
        elif reverse_m >= 3.0:
            rew -= 8.0
            done = True
            terminal = True
            reason = "reverse"

        return StepEval(
            station=s_val, lateral=lat, clearance=clr,
            roll=roll, pitch=pitch, yaw=yaw, heading_err=herr,
            reward=float(rew), done=done, terminal=terminal, reason=reason,
        )
