"""Live MATRiX v1.1.2 M1 Official [Stair] + Original 3DGS Episode Worker.

Runs inside an isolated MATRiX instance namespace (or single-instance mode), reads live
Zenoh Odom + IMU + Dual-Airy LiDAR via perception_bridge (100% identical BEV to R12),
fetches live 64x64 Original 3DGS front-cam RGB over /tmp/m3dgs/gs3d.sock, and drives M1
strictly in EMatrixMotionAction.Stair with direct non-holonomic (vx, wz) commands (vy=0).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import socket
import struct
import sys
import time
import numpy as np

from matrix_mc_udp_test import UdpRobotController
from control import attitude
from odometry import planar_velocity
from perception_bridge import Stream, Memory, load_env_config, load_env_config
from reward_referee import TrailReferee

# Calibration verified on MATRiX v1.1.2 M1 Stair
FORWARD_SCALE = 1.715
YAW_SCALE = 0.848
STEEP_ESCAPE_WZ = 0.35
GS3D_REQ_FMT = "<BHHff7f"
DREAMER_HDR_FMT = "<BIfBBB"


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


class GS3DClient:
    def __init__(self, sock_path: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(sock_path)

    def render_front(self, pose: np.ndarray, size: int = 64, fov: float = 95.0, pitch: float = -14.0) -> np.ndarray:
        req = struct.pack(GS3D_REQ_FMT, 0, size, size, fov, pitch, *[float(v) for v in pose[:7]])
        self.sock.sendall(req)
        nbytes = struct.unpack("<I", recv_exact(self.sock, 4))[0]
        raw = recv_exact(self.sock, nbytes)
        return np.frombuffer(raw, dtype=np.uint8).reshape(size, size, 3).copy()

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


class DreamerClient:
    def __init__(self, sock_path: str):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(sock_path)

    def act(self, wid: int, rgb: np.ndarray, bev: np.ndarray, state: np.ndarray, prev_act: np.ndarray,
            reward: float, is_first: bool, is_last: bool, is_terminal: bool) -> np.ndarray:
        hdr = struct.pack(
            DREAMER_HDR_FMT, 0, int(wid), float(reward),
            int(bool(is_first)), int(bool(is_last)), int(bool(is_terminal)),
        )
        body = (
            np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
            + np.ascontiguousarray(bev, dtype=np.uint8).tobytes()
            + np.ascontiguousarray(state, dtype=np.float32).tobytes()
            + np.ascontiguousarray(prev_act, dtype=np.float32).tobytes()
        )
        self.sock.sendall(hdr + body)
        res = recv_exact(self.sock, 8)
        a_vx, a_wz = struct.unpack("<2f", res)
        return np.array([a_vx, a_wz], dtype=np.float32)

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


class Commands:
    def __init__(self, js_dir: Path):
        self.path = js_dir
        self.idx = 0

    def send(self, f_cmd: float, w_cmd: float, stair: bool = False):
        target = self.path / f"col_cmd_{self.idx}.js"
        tmp = target.with_suffix(".tmp")
        payload = {"v": [float(f_cmd), 0.0, float(w_cmd)], "stair": bool(stair), "expires": int(time.time() * 1000) + 600}
        tmp.write_text("module.exports=" + json.dumps(payload) + ";")
        tmp.replace(target)
        self.idx += 1


def steep_for_escape(steep: bool, pitch: float, roll: float) -> bool:
    return steep or abs(pitch) > 0.10 or abs(roll) > 0.12


class OnboardAntiStuckFSM:
    """Pure-onboard localization-free deadlock escape FSM (identical design to Orin safety_controller.py).

    Uses onboard 2D odom displacement, Dual-Airy BEV and IMU tilt (ZERO route privilege).
    """

    def __init__(self, progress_m: float = 0.14, trigger_s: float = 4.0,
                 rev_s: float = 0.8, turn_s: float = 1.2, cooldown_s: float = 3.0):
        self.progress_m = progress_m
        self.trigger_s = trigger_s
        self.rev_s = rev_s
        self.turn_s = turn_s
        self.cooldown_s = cooldown_s
        self.reset()

    def reset(self):
        self.anchor_xy = None
        self.stagnation_s = 0.0
        self.phase = "idle"
        self.phase_t = 0.0
        self.cooldown_t = 0.0
        self.turn_sign = 1.0
        self.attempts = 0
        self.triggers = 0

    def step(self, xy: np.ndarray, vx_mps: float, wz_rps: float,
             bev: np.ndarray, lx: np.ndarray, ly: np.ndarray, dt: float = 0.20, *,
             steep: bool = False, pitch: float = 0.0, roll: float = 0.0) -> tuple[float, float, bool]:
        tilted = steep_for_escape(steep, pitch, roll)
        if self.anchor_xy is None:
            self.anchor_xy = xy.copy()
        disp = float(np.hypot(xy[0] - self.anchor_xy[0], xy[1] - self.anchor_xy[1]))
        if disp >= self.progress_m:
            self.anchor_xy = xy.copy()
            self.stagnation_s = 0.0
            if self.phase == "idle":
                self.attempts = 0
        elif self.phase == "idle":
            self.stagnation_s += dt

        if self.cooldown_t > 0.0:
            self.cooldown_t = max(0.0, self.cooldown_t - dt)

        sup = bev[..., 2] > 127
        left_open = float(np.mean(sup[(lx >= 0.4) & (lx <= 3.0) & (ly > 0.15) & (ly <= 2.2)]))
        right_open = float(np.mean(sup[(lx >= 0.4) & (lx <= 3.0) & (ly < -0.15) & (ly >= -2.2)]))
        rear_open = float(np.mean(sup[(lx >= -1.4) & (lx <= -0.35) & (np.abs(ly) <= 0.65)]))

        if self.phase == "idle":
            if self.stagnation_s >= self.trigger_s and self.cooldown_t <= 0.0:
                pref = 1.0 if left_open >= right_open else -1.0
                self.turn_sign = pref if (self.attempts % 2 == 0) else -pref
                self.attempts += 1
                self.triggers += 1
                self.phase = "reverse" if not tilted and rear_open >= 0.20 else "turn"
                self.phase_t = 0.0
                self.stagnation_s = 0.0

        if self.phase == "reverse" and tilted:
            self.phase = "turn"
            self.phase_t = 0.0

        if self.phase == "reverse":
            self.phase_t += dt
            if self.phase_t >= self.rev_s:
                self.phase = "turn"
                self.phase_t = 0.0
            return -0.14, 0.22 * self.turn_sign, True

        if self.phase == "turn":
            self.phase_t += dt
            if self.phase_t >= self.turn_s:
                self.phase = "idle"
                self.phase_t = 0.0
                self.cooldown_t = self.cooldown_s
                self.anchor_xy = xy.copy()
            if tilted:
                return 0.0, STEEP_ESCAPE_WZ * self.turn_sign, True
            return 0.08, 0.55 * self.turn_sign, True

        return vx_mps, wz_rps, False


def action_to_stair_cmd(
    act: np.ndarray,
    pitch: float = 0.0,
    roll: float = 0.0,
    steep: bool = False,
    prev_cmd_mps: tuple[float, float] | None = None,
    gain_scale: float = 1.0,
    override_mps: tuple[float, float] | None = None,
) -> tuple[float, float, tuple[float, float]]:
    # Direct end-to-end non-holonomic control (vy = 0 strictly) with:
    #   1) Exact v2-compatible linear forward band [0.0, +0.58] m/s for a_vx in [-1.0, +1.0]
    #      (preserves 100% of v2_stage2_online's 8809-update stair & corridor mastery)
    #   2) Optional pure-onboard localization-free Anti-Stuck Escape override (vx=-0.14 / open-side turn)
    #   3) v2 pure on-board IMU/BEV M1 [Stair] steep stability envelope
    #   4) ZXJ-style physical command slew-rate limiter (smooth stair transitions)
    if override_mps is not None:
        vx_mps, wz_rps = float(override_mps[0]), float(override_mps[1])
    else:
        a_vx = float(np.clip(act[0], -1.0, 1.0))
        a_wz = float(np.clip(act[1], -1.0, 1.0))
        vx_mps = ((a_vx + 1.0) * 0.5) * 0.58             # [0.0, +0.58] m/s (exact v2 contract)
        wz_rps = a_wz * 0.90                             # [-0.90, +0.90] rad/s
        if vx_mps > 0.0:
            vx_mps *= max(0.38, 1.0 - 0.45 * abs(a_wz))
    stair_env = steep or abs(pitch) > 0.14 or abs(roll) > 0.16
    stair_steep = abs(pitch) > 0.24 or abs(roll) > 0.24
    if vx_mps > 0.0 and stair_env:
        vx_mps = min(vx_mps, 0.30)
        if stair_steep:
            vx_mps = min(vx_mps, 0.22)
    if prev_cmd_mps is not None:
        # 5 Hz step (dt = 0.20 s): max_dvx = 0.70 m/s^2 * 0.2 = 0.14 m/s, max_dwz = 2.0 rad/s^2 * 0.2 = 0.40 rad/s
        # (1.0 rad/s^2 -> 0.20 rad/s on stairs, same as Orin safety_controller slew_wz_radps2)
        vx_mps = prev_cmd_mps[0] + float(np.clip(vx_mps - prev_cmd_mps[0], -0.14, 0.14))
        dwz = 0.20 if stair_env else 0.40
        wz_rps = prev_cmd_mps[1] + float(np.clip(wz_rps - prev_cmd_mps[1], -dwz, dwz))
    if stair_env:
        # v4.1 stair yaw envelope: v4 flips (676/707/711/722m) all followed +-0.6..1.0 rad/s yaw zigzag on stairs
        wz_cap = 0.30 if stair_steep else 0.45
        wz_rps = float(np.clip(wz_rps, -wz_cap, wz_cap))
    if override_mps is not None and steep_for_escape(steep, pitch, roll):
        # A stationary escape turn must stop immediately, even after slew and DR gain.
        vx_mps = 0.0
        limit = STEEP_ESCAPE_WZ / max(1.0, gain_scale)
        wz_rps = float(np.clip(wz_rps, -limit, limit))
    f_cmd = float(np.clip((vx_mps * gain_scale) / FORWARD_SCALE, -0.14, 0.38))
    w_cmd = float(np.clip((wz_rps * gain_scale) / YAW_SCALE, -1.0, 1.0))
    return f_cmd, w_cmd, (vx_mps, wz_rps)


def apply_train_dr(
    rgb: np.ndarray,
    bev: np.ndarray,
    rng: np.random.Generator,
    rgb_alpha: float,
    rgb_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """ZXJ-inspired Sim2Real domain randomization on RGB + Dual-Airy BEV (train only)."""
    rf = np.clip((rgb.astype(np.float32) - 127.5) * rgb_alpha + 127.5 + rgb_beta, 0.0, 255.0)
    if rng.random() < 0.12:
        y0 = int(rng.integers(0, 56))
        x0 = int(rng.integers(0, 56))
        rf[y0:y0 + 8, x0:x0 + 8] = 0.0
    rgb_dr = rf.astype(np.uint8)

    bev_dr = bev.copy()
    drop = rng.random((64, 64)) < 0.03
    if rng.random() < 0.10:
        y0 = int(rng.integers(0, 58))
        x0 = int(rng.integers(0, 58))
        drop[y0:y0 + 6, x0:x0 + 6] = True
    bev_dr[drop, :3] = 0
    bev_dr[drop, 3] = 255  # mark unknown
    bev_dr[:, :, 4] = 0    # strictly zero route channel
    return rgb_dr, bev_dr


def expert_action(ev, steep: bool, rng: np.random.Generator, mode: str, noise_state: np.ndarray, step_idx: int, stall_s: float = 0.0) -> np.ndarray:
    herr = float(ev.heading_err)
    lat_corr = float(np.clip(-0.38 * ev.lateral, -0.50, 0.50))
    des_yaw = float(np.clip(1.40 * (herr + lat_corr), -0.90, 0.90))
    max_v = 0.28 if (steep or abs(ev.pitch) > 0.14 or abs(herr) > 0.35) else 0.54
    des_vx = max_v * max(0.0, math.cos(min(abs(herr), math.pi / 2)))
    if abs(herr) > 0.85:
        des_vx = 0.0

    a_vx = float(np.clip((des_vx / 0.58) * 2.0 - 1.0, -1.0, 1.0))
    a_wz = float(np.clip(des_yaw / 0.90, -1.0, 1.0))
    act = np.array([a_vx, a_wz], dtype=np.float32)

    if mode == "clean" or stall_s > 2.2:
        return act
    # Ornstein-Uhlenbeck exploration noise for diverse off-center recovery trajectories
    noise_state[:] = 0.82 * noise_state + rng.normal(0.0, 0.14 if mode == "noisy" else 0.24, size=2)
    if mode == "probe" and (step_idx % 25) < 6:
        # Deliberate brief lateral veer followed by expert recovery
        act[1] = float(np.clip(act[1] + noise_state[1] * 1.4, -1.0, 1.0))
        act[0] = float(np.clip(act[0] + noise_state[0] * 0.5, -1.0, 1.0))
    else:
        act = np.clip(act + noise_state, -1.0, 1.0).astype(np.float32)
    return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--js", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True, help="Instance UeSim/Content/model/config/config.json")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--route", type=Path, required=True)
    ap.add_argument("--ground", type=Path, required=True)
    ap.add_argument("--gs3d-sock", default="/tmp/m3dgs/gs3d.sock")
    ap.add_argument("--dreamer-sock", default="/tmp/m3dgs/dreamer.sock")
    ap.add_argument("--driver", choices=["expert_mix", "dreamer"], default="expert_mix")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=260)
    ap.add_argument("--window-end", type=float, default=722.5)
    ap.add_argument("--end-epoch", type=int, default=0)
    ap.add_argument("--eval-full", action="store_true", help="Full-course eval mode (disable 16s early stall, use 35s stall)")
    ap.add_argument("--dr", action="store_true", help="Enable Sim2Real RGB/BEV/IMU/action domain randomization (train only)")
    ap.add_argument("--anti-stuck", choices=["on", "off"], default="on")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    spawn_spec = json.loads((args.run / "spawn.json").read_text()) if (args.run / "spawn.json").exists() else {}
    referee = TrailReferee(args.route, args.ground, np.array([-5.75609605, -15.03482884, -0.62920463], dtype=np.float64))
    nav_cfg = load_env_config()
    sensor_cfg = json.loads(args.config.read_text())["robot"]["sensors"]
    memory = Memory(nav_cfg, sensor_cfg)

    stream = Stream()
    cmds = Commands(args.js)
    udp = UdpRobotController("127.0.0.1", 7447, 20, False)
    gs_client = GS3DClient(args.gs3d_sock)
    dr_client = DreamerClient(args.dreamer_sock) if args.driver == "dreamer" else None

    mix_mode = "clean"
    if args.driver == "expert_mix":
        r = rng.random()
        mix_mode = "clean" if r < 0.45 else ("noisy" if r < 0.80 else "probe")
    noise_state = np.zeros(2, dtype=np.float32)

    ep_rgb, ep_bev, ep_state, ep_act, ep_rew = [], [], [], [], []
    ep_first, ep_last, ep_term = [], [], []
    ep_pose, ep_s, ep_lat, ep_clr, ep_nc, ep_steep = [], [], [], [], [], []
    ep_escape = []
    reason = "unknown"

    try:
        # 1) Stand up and switch strictly to M1 Official Stair mode
        udp.stand(4)
        if not stream.odom or not stream.imu:
            reason = "no_odom_or_imu"
            return
        cmds.send(0.0, 0.0, stair=True)
        until = time.monotonic() + 8.0
        stair_ack = False
        while time.monotonic() < until:
            log_txt = (args.run / "console.log").read_text(errors="replace") if (args.run / "console.log").exists() else ""
            if "COL_STAIR_ACK true" in log_txt or "NAV_STAIR true" in log_txt:
                stair_ack = True
                break
            time.sleep(0.1)
        if not stair_ack:
            reason = "stair_rejected"
            return

        # 2) Wait for Dual-Airy LiDAR frames
        deadline = time.monotonic() + 25.0
        while not all(side in stream.latest for side in ("front_lidar", "rear_lidar")):
            if time.monotonic() > deadline:
                reason = "airy_timeout"
                return
            time.sleep(0.05)

        memory.clear()
        prev_s = float(spawn_spec.get("station_m", spawn_spec.get("s", 0.75)))
        best_s = prev_s
        stall_s = 0.0
        stall_limit = 35.0 if args.eval_full else 16.0
        anti_stuck = OnboardAntiStuckFSM()
        prev_act = np.zeros(2, dtype=np.float32)
        prev_prev_act = np.zeros(2, dtype=np.float32)
        prev_cmd_mps = (0.0, 0.0)
        use_dr = bool(args.dr and not args.eval_full)
        dr_rgb_alpha = float(rng.uniform(0.86, 1.14)) if use_dr else 1.0
        dr_rgb_beta = float(rng.uniform(-22.0, 22.0)) if use_dr else 0.0
        dr_pitch_bias = float(rng.uniform(-0.02, 0.02)) if use_dr else 0.0
        dr_roll_bias = float(rng.uniform(-0.02, 0.02)) if use_dr else 0.0
        dr_gain_scale = float(rng.uniform(0.90, 1.10)) if use_dr else 1.0
        prev_xy = None
        odo_dist = float(prev_s)
        init_yaw = None
        next_tick = None
        last_stamp = None

        for step_idx in range(args.max_steps):
            if args.end_epoch > 0 and time.time() >= args.end_epoch:
                reason = "time_limit"
                break
            # 5 Hz (0.20s sim time) control loop
            t_loop = time.monotonic()
            odom = None
            while True:
                if not stream.odom:
                    reason = "odom_empty"
                    break
                cur = stream.odom[-1]
                if time.monotonic() - cur[0] > 2.0:
                    reason = "odom_timeout"
                    break
                arrival, stamp, xyzq, twist = cur
                if next_tick is None or stamp >= next_tick - 0.003:
                    odom = cur
                    break
                if last_stamp is not None and stamp < last_stamp - 1e-4:
                    reason = "clock_reset"
                    break
                if time.monotonic() - t_loop > 3.0:
                    reason = "tick_timeout"
                    break
                time.sleep(0.005)
            if odom is None:
                break

            arrival, stamp, xyzq, twist = odom
            pose = np.asarray(xyzq, dtype=np.float32)
            last_stamp = stamp
            roll, pitch, yaw = attitude(pose[3:7])

            if next_tick is None:
                next_tick = stamp + 0.20
                init_yaw = yaw + (0.035 if prev_s < 2.0 else 0.0)
                prev_xy = pose[:2].copy()
            else:
                next_tick += max(1, int((stamp - next_tick + 0.003) / 0.20) + 1) * 0.20

            # Dual-Airy LiDAR BEV (100% identical to R12)
            bev, _ = memory.update(stream, pose, stamp, yaw)
            if step_idx == 0 and not np.any(bev[..., 3] == 0):
                # Wait briefly for first registered LiDAR cells
                t_lid = time.monotonic() + 4.0
                while not np.any(bev[..., 3] == 0) and time.monotonic() < t_lid:
                    time.sleep(0.04)
                    arrival, stamp, xyzq, twist = stream.odom[-1]
                    pose = np.asarray(xyzq, dtype=np.float32)
                    roll, pitch, yaw = attitude(pose[3:7])
                    bev, _ = memory.update(stream, pose, stamp, yaw)

            # Original 3DGS front-mounted camera RGB (64x64x3)
            rgb = gs_client.render_front(pose, size=64)
            if use_dr:
                rgb, bev = apply_train_dr(rgb, bev, rng, dr_rgb_alpha, dr_rgb_beta)

            # 13D proprioception state (STRICT ZERO ROUTE PRIVILEGE: dims 5,6 = 0)
            if prev_xy is not None:
                dp = pose[:2] - prev_xy
                fwd_step = float(dp[0] * math.cos(yaw) + dp[1] * math.sin(yaw))
                if 0.0 < fwd_step < 0.60:
                    odo_dist += fwd_step
                prev_xy = pose[:2].copy()
            imu = min(list(stream.imu)[-45:], key=lambda x: abs(x[1] - stamp))
            ir, ip, _ = attitude(imu[2])
            ir_obs = ir + dr_roll_bias
            ip_obs = ip + dr_pitch_bias
            vel = planar_velocity(stream.odom, stamp, pose, yaw)
            steep_flag = float(memory.last_steep or (abs(ip_obs) > 0.140) or (memory.last_front_unk > 0.72))
            state = np.array([
                min(odo_dist / 1000.0, 0.722),
                math.cos(yaw - init_yaw),
                math.sin(yaw - init_yaw),
                ip_obs,
                ir_obs,
                0.0,  # ZERO ROUTE PRIVILEGE
                0.0,  # ZERO ROUTE PRIVILEGE
                float(vel[0]),
                float(vel[1]),
                float(vel[2]),
                float(prev_act[0]),
                float(prev_act[1]),
                steep_flag,
            ], dtype=np.float32)

            # Referee-only reward & termination (NEVER passed to policy)
            if step_idx == 0:
                s0, lat0, clr0, _, _, _, _, herr0 = referee.locate(pose, prev_s)
                if clr0 < 0.26 or abs(roll) > 0.80 or abs(pitch) > 0.80:
                    reason = "stand_failed"
                    break
                prev_s = best_s = s0
                ev = referee.step_reward(pose, prev_s, prev_act, prev_act, 0.0, args.window_end, 0.0)
                ev.reward = 0.0
                ev.done = False
                ev.terminal = False
                ev.reason = ""
            else:
                ev = referee.step_reward(pose, prev_s, prev_act, prev_prev_act, stall_s if not args.eval_full else (stall_s * 16.0 / stall_limit), args.window_end, max(0.0, best_s - prev_s))
                if ev.station > best_s + 0.05:
                    best_s = ev.station
                    stall_s = 0.0
                else:
                    stall_s += 0.20
                prev_s = ev.station

            is_first = (step_idx == 0)
            is_last = bool(ev.done or step_idx == args.max_steps - 1)
            is_term = bool(ev.terminal)

            if args.driver == "dreamer":
                act = dr_client.act(args.worker_id, rgb, bev, state, prev_act, ev.reward, is_first, is_last, is_term)
            else:
                act = np.zeros(2, dtype=np.float32) if is_last else expert_action(ev, bool(steep_flag > 0.5), rng, mix_mode, noise_state, step_idx, stall_s=stall_s)

            esc_active = False
            if is_last:
                f_cmd, w_cmd = 0.0, 0.0
                prev_cmd_mps = (0.0, 0.0)
                cmds.send(0.0, 0.0)
            else:
                override_mps = None
                if args.anti_stuck == "on":
                    esc_vx, esc_wz, esc_active = anti_stuck.step(
                        pose[:2],
                        float(((np.clip(act[0], -1.0, 1.0) + 1.0) * 0.5) * 0.58),
                        float(np.clip(act[1], -1.0, 1.0) * 0.90),
                        bev, memory.local[..., 0], memory.local[..., 1],
                        dt=0.20, steep=steep_flag > 0.5, pitch=ip, roll=ir,
                    )
                    if esc_active:
                        override_mps = (esc_vx, esc_wz)
                f_cmd, w_cmd, prev_cmd_mps = action_to_stair_cmd(
                    act, pitch=ip, roll=ir, steep=bool(steep_flag > 0.5),
                    prev_cmd_mps=prev_cmd_mps, gain_scale=dr_gain_scale,
                    override_mps=override_mps,
                )
                cmds.send(f_cmd, w_cmd)

            ep_rgb.append(rgb)
            ep_bev.append(bev)
            ep_state.append(state)
            ep_act.append(act)
            ep_rew.append(np.float32(ev.reward))
            ep_first.append(is_first)
            ep_last.append(is_last)
            ep_term.append(is_term)
            ep_pose.append(pose)
            ep_s.append(np.float32(ev.station))
            ep_lat.append(np.float32(ev.lateral))
            ep_clr.append(np.float32(ev.clearance))
            ep_nc.append(np.array([f_cmd, 0.0, w_cmd], dtype=np.float32))
            ep_steep.append(bool(steep_flag > 0.5))
            ep_escape.append(esc_active)
            prev_prev_act = prev_act.copy()
            prev_act = act

            if is_last:
                reason = ev.reason or "max_steps"
                break
    finally:
        cmds.send(0.0, 0.0)
        stream.close()
        gs_client.close()
        if dr_client is not None:
            dr_client.close()

    if len(ep_rgb) >= 8:
        args.output.mkdir(parents=True, exist_ok=True)
        out_p = args.output / f"{args.run.name}.npz"
        tmp_p = out_p.with_suffix(".tmp.npz")
        np.savez(
            tmp_p,
            rgb=np.stack(ep_rgb, axis=0),
            bev=np.stack(ep_bev, axis=0),
            state=np.stack(ep_state, axis=0),
            action=np.stack(ep_act, axis=0),
            reward=np.asarray(ep_rew, dtype=np.float32),
            is_first=np.asarray(ep_first, dtype=bool),
            is_last=np.asarray(ep_last, dtype=bool),
            is_terminal=np.asarray(ep_term, dtype=bool),
            pose=np.stack(ep_pose, axis=0),
            station=np.asarray(ep_s, dtype=np.float32),
            lateral=np.asarray(ep_lat, dtype=np.float32),
            clearance=np.asarray(ep_clr, dtype=np.float32),
            norm_command=np.stack(ep_nc, axis=0),
            steep=np.asarray(ep_steep, dtype=bool),
            escape=np.asarray(ep_escape, dtype=bool),
            reason=np.array(reason),
            driver=np.array(f"{args.driver}_{mix_mode}" if args.driver == "expert_mix" else args.driver),
        )
        tmp_p.replace(out_p)
        print(f"[worker-{args.worker_id}] saved {out_p.name}: T={len(ep_rgb)}, s={ep_s[0]:.1f}->{ep_s[-1]:.1f}m, ret={float(np.sum(ep_rew)):.1f}, esc={anti_stuck.triggers}, reason={reason}", flush=True)
    else:
        print(f"[worker-{args.worker_id}] skipped short ep ({len(ep_rgb)} steps, reason={reason})", flush=True)


if __name__ == "__main__":
    main()
