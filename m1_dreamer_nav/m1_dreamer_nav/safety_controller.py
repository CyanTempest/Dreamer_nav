"""Safety envelope (v2 steep-stair IMU/BEV), ZXJ command slew limiter, and anti-stuck escape FSM.

All logic is 100% onboard and localization/route-free:
  1. Hard attitude abort & sensor freshness cutoff.
  2. v2 steep-stair speed envelope (slashed physical flips 16 -> 1 in MATRiX).
  3. Onboard deterministic anti-stuck escape (micro-reverse + turn toward open BEV corridor).
  4. ZXJ-style physical command slew-rate limiter (smooth dvx/dt, dwz/dt on stairs).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .bev_builder import BevMetrics


@dataclass
class ControlDecision:
    vx: float
    wz: float
    mode: str  # "normal" | "steep_cap" | "escape_reverse" | "escape_turn" | "safety_stop"
    reason: str
    stagnation_s: float


class SafetyAndAntiStuckController:
    def __init__(self, cfg: dict):
        ctrl = cfg.get("control", {})
        saf = cfg.get("safety", {})
        anti = cfg.get("anti_stuck", {})

        self.max_vx_fwd = float(ctrl.get("max_vx_forward", 0.40))
        self.max_vx_rev = float(ctrl.get("max_vx_reverse", 0.18))
        self.max_wz = float(ctrl.get("max_wz", 0.55))
        self.slew_vx = float(ctrl.get("slew_vx_mps2", 0.50))
        self.slew_wz = float(ctrl.get("slew_wz_radps2", 1.00))

        self.pitch_slow = float(saf.get("pitch_slow_rad", 0.14))
        self.roll_slow = float(saf.get("roll_slow_rad", 0.16))
        self.vx_slow_cap = float(saf.get("vx_slow_cap", 0.30))
        self.pitch_steep = float(saf.get("pitch_steep_rad", 0.24))
        self.roll_steep = float(saf.get("roll_steep_rad", 0.24))
        self.vx_steep_cap = float(saf.get("vx_steep_cap", 0.22))
        self.wz_slow_cap = float(saf.get("wz_slow_cap", 0.45))
        self.wz_steep_cap = float(saf.get("wz_steep_cap", 0.30))
        self.pitch_abort = float(saf.get("pitch_abort_rad", 0.62))
        self.roll_abort = float(saf.get("roll_abort_rad", 0.58))
        self.yaw_slow_gain = float(saf.get("yaw_slowdown_gain", 0.45))
        self.yaw_slow_floor = float(saf.get("yaw_slowdown_floor", 0.38))
        self.front_stop_m = float(saf.get("front_stop_clearance_m", 0.45))
        self.rear_rev_m = float(saf.get("rear_reverse_clearance_m", 0.55))

        self.anti_enabled = bool(anti.get("enabled", True))
        self.trigger_s = float(anti.get("trigger_seconds", 4.0))
        self.min_cmd_vx = float(anti.get("min_cmd_vx_for_stall", 0.08))
        self.rev_vx = float(anti.get("reverse_vx", -0.14))
        self.rev_s = float(anti.get("reverse_seconds", 0.9))
        self.turn_wz = float(anti.get("turn_wz", 0.42))
        self.escape_pitch = float(anti.get("no_reverse_pitch_rad", 0.10))
        self.escape_roll = float(anti.get("no_reverse_roll_rad", 0.12))
        self.steep_turn_wz = float(anti.get("steep_turn_wz", 0.35))
        self.turn_s = float(anti.get("turn_seconds", 1.4))
        self.cooldown_s = float(anti.get("cooldown_seconds", 3.0))

        self.prev_vx = 0.0
        self.prev_wz = 0.0
        self.escape_phase = "idle"  # "idle" | "reverse" | "turn"
        self.escape_phase_end = 0.0
        self.escape_turn_dir = 1.0
        self.cooldown_until = 0.0

    def reset(self) -> None:
        self.prev_vx = 0.0
        self.prev_wz = 0.0
        self.escape_phase = "idle"
        self.escape_phase_end = 0.0
        self.cooldown_until = 0.0

    def _slew(self, target_vx: float, target_wz: float, dt: float) -> Tuple[float, float]:
        dt = max(1e-3, min(float(dt), 0.5))
        vx = self.prev_vx + float(np.clip(target_vx - self.prev_vx, -self.slew_vx * dt, self.slew_vx * dt))
        wz = self.prev_wz + float(np.clip(target_wz - self.prev_wz, -self.slew_wz * dt, self.slew_wz * dt))
        self.prev_vx = vx
        self.prev_wz = wz
        return vx, wz

    def step(
        self,
        raw_vx: float,
        raw_wz: float,
        roll: float,
        pitch: float,
        metrics: BevMetrics,
        stagnation_s: float,
        now_s: float,
        dt: float,
        sensor_fresh: bool = True,
    ) -> ControlDecision:
        # 1. Hard safety cutoffs (attitude or stale sensors)
        if not sensor_fresh:
            self.prev_vx = 0.0
            self.prev_wz = 0.0
            self.escape_phase = "idle"
            return ControlDecision(0.0, 0.0, "safety_stop", "stale_sensor", stagnation_s)

        if abs(roll) > self.roll_abort or abs(pitch) > self.pitch_abort:
            self.prev_vx = 0.0
            self.prev_wz = 0.0
            self.escape_phase = "idle"
            return ControlDecision(0.0, 0.0, "safety_stop", f"tilt_abort(r={roll:.2f},p={pitch:.2f})", stagnation_s)

        # 2. Anti-stuck escape FSM (pure onboard LiDAR-checked recovery)
        steep_bev = metrics.front_steep_rise_m > 0.143  # nav4 steep_rise = 1/7
        if self.anti_enabled:
            tilted = steep_bev or abs(pitch) > self.escape_pitch or abs(roll) > self.escape_roll
            if self.escape_phase == "idle":
                if (
                    now_s >= self.cooldown_until
                    and stagnation_s >= self.trigger_s
                    and (raw_vx >= self.min_cmd_vx or metrics.front_clearance_m <= self.front_stop_m + 0.15)
                ):
                    # Choose turn direction toward the more open side of the BEV corridor
                    self.escape_turn_dir = 1.0 if metrics.left_open_score >= metrics.right_open_score else -1.0
                    if not tilted and metrics.rear_clearance_m >= self.rear_rev_m:
                        self.escape_phase = "reverse"
                        self.escape_phase_end = now_s + self.rev_s
                    else:
                        self.escape_phase = "turn"
                        self.escape_phase_end = now_s + self.turn_s

            if self.escape_phase == "reverse":
                if tilted or now_s >= self.escape_phase_end or metrics.rear_clearance_m < self.rear_rev_m * 0.85:
                    self.escape_phase = "turn"
                    self.escape_phase_end = now_s + self.turn_s
                else:
                    vx, wz = self._slew(max(self.rev_vx, -self.max_vx_rev), 0.15 * self.escape_turn_dir, dt)
                    return ControlDecision(vx, wz, "escape_reverse", "anti_stuck_backup", stagnation_s)

            if self.escape_phase == "turn":
                if now_s >= self.escape_phase_end:
                    self.escape_phase = "idle"
                    self.cooldown_until = now_s + self.cooldown_s
                else:
                    turn_wz = min(self.turn_wz, self.max_wz)
                    if tilted:
                        turn_wz = min(turn_wz, self.steep_turn_wz)
                        # Remove unsafe carryover before slewing toward the open side.
                        self.prev_vx = 0.0
                        self.prev_wz = float(np.clip(self.prev_wz, -turn_wz, turn_wz))
                    vx, wz = self._slew(0.0 if tilted else 0.04, self.escape_turn_dir * turn_wz, dt)
                    return ControlDecision(vx, wz, "escape_turn", "anti_stuck_turn_to_open", stagnation_s)

        # 3. Normal policy command clamped by v2 steep-stair IMU/BEV stability envelope
        vx = float(np.clip(raw_vx, -self.max_vx_rev, self.max_vx_fwd))
        wz = float(np.clip(raw_wz, -self.max_wz, self.max_wz))
        mode = "normal"
        reason = "policy"

        # Near-obstacle forward / reverse hard guard
        if vx > 0.0 and metrics.front_clearance_m < self.front_stop_m:
            vx = 0.0
            # Gentle bias toward open corridor instead of deadlocking head-on
            if abs(wz) < 0.12:
                wz = 0.25 if metrics.left_open_score >= metrics.right_open_score else -0.25
            mode = "steep_cap"
            reason = f"front_clearance({metrics.front_clearance_m:.2f}m)"
        elif vx < 0.0 and metrics.rear_clearance_m < self.rear_rev_m:
            vx = 0.0
            mode = "steep_cap"
            reason = f"rear_clearance({metrics.rear_clearance_m:.2f}m)"

        # v4.1 stair yaw envelope (matches sim worker; v4 flips all followed stair yaw zigzag)
        wz_cap = None
        if abs(pitch) > self.pitch_steep or abs(roll) > self.roll_steep:
            wz_cap = self.wz_steep_cap
        elif abs(pitch) > self.pitch_slow or abs(roll) > self.roll_slow or steep_bev:
            wz_cap = self.wz_slow_cap
        if wz_cap is not None:
            wz = float(np.clip(wz, -wz_cap, wz_cap))

        # v2 IMU + BEV steep-stair speed envelope (proven 16 -> 1 flips!)
        if vx > 0.0:
            if abs(pitch) > self.pitch_steep or abs(roll) > self.roll_steep:
                vx = min(vx, self.vx_steep_cap)
                mode = "steep_cap"
                reason = f"imu_steep(p={pitch:.2f},r={roll:.2f})"
            elif abs(pitch) > self.pitch_slow or abs(roll) > self.roll_slow or steep_bev:
                vx = min(vx, self.vx_slow_cap)
                mode = "steep_cap"
                reason = "stair_envelope"

            # Yaw-coupled speed modulation (matches v2 worker)
            a_wz_norm = min(1.0, abs(wz) / max(self.max_wz, 1e-6))
            yaw_scale = max(self.yaw_slow_floor, 1.0 - self.yaw_slow_gain * a_wz_norm)
            vx *= yaw_scale

        # 4. ZXJ-style physical command slew limiter (stair yaw cap is hard, applied after slew)
        vx_out, wz_out = self._slew(vx, wz, dt)
        if wz_cap is not None:
            wz_out = float(np.clip(wz_out, -wz_cap, wz_cap))
            self.prev_wz = wz_out
        return ControlDecision(vx_out, wz_out, mode, reason, stagnation_s)
