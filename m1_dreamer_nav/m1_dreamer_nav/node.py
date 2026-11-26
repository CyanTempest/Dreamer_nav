"""Live ROS2/Zenoh + M1 Robot SDK closed-loop DreamerV3 navigation node for Jetson Orin.

Safety-first workflow:
  - Default mode is OBSERVE (`--dry-run`): computes Dual-Airy BEV + 64x64 RGB + 13D state
    and runs policy + safety envelope + anti-stuck FSM without claiming robot control.
  - Motion requires explicit `--enable-motion` AND ROS2 trigger `/m1_dreamer/start`.
  - Supports M1 Official `[Stair]` mode (`--mode stair`) and `[Walk]` mode (`--mode walk`).
  - Strictly enforces zero route privilege (`state[5:7] = 0`) and `vy = 0`.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from .bev_builder import DualAiryBevBuilder, OnboardStagnationTracker
from .policy_runner import create_policy
from .safety_controller import SafetyAndAntiStuckController
from .sdk_client import M1SdkBridgeClient


def pointcloud2_to_xyz(msg, max_points: int = 45000) -> np.ndarray:
    fmt_map = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    fields = {f.name: f for f in msg.fields}
    endian = ">" if msg.is_bigendian else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [endian + fmt_map[fields[k].datatype] for k in ("x", "y", "z")],
            "offsets": [fields[k].offset for k in ("x", "y", "z")],
            "itemsize": msg.point_step,
        }
    )
    arr = np.ndarray(
        (msg.height, msg.width),
        dtype=dtype,
        buffer=msg.data,
        strides=(msg.row_step, msg.point_step),
    ).reshape(-1)
    stride = max(1, math.ceil(len(arr) / max_points))
    pts = np.column_stack([arr[k][::stride] for k in ("x", "y", "z")]).astype(np.float32)
    return pts[np.isfinite(pts).all(axis=1)]


class RtspFrontCamera:
    """Fallback OpenCV RTSP reader if compressed ROS2 front camera topic is absent."""

    def __init__(self, url: str):
        self.url = url
        self.lock = threading.Lock()
        self.frame_rgb: Optional[np.ndarray] = None
        self.frame_time: float = -1e9
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                time.sleep(1.0)
                continue
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not self._stop.is_set():
                ok, bgr = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with self.lock:
                    self.frame_rgb = rgb
                    self.frame_time = time.monotonic()
            cap.release()
            time.sleep(0.5)

    def latest(self) -> tuple[Optional[np.ndarray], float]:
        with self.lock:
            return self.frame_rgb, self.frame_time

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def build_proprio_state_13d(
    sdk_state: dict,
    odo_dist_m: float,
    rel_yaw_rad: float,
    prev_act_vx: float,
    prev_act_wz: float,
    steep_flag: float,
) -> np.ndarray:
    """Assemble strict zero-privilege 13D state matching matrix_3dgs_worker.py (state[5:7] ALWAYS 0.0)."""
    st = np.zeros(13, dtype=np.float32)
    mc_vel = sdk_state.get("mc_vel", [0.0, 0.0, 0.0])
    st[0] = float(min(odo_dist_m / 1000.0, 0.722))
    st[1] = float(math.cos(rel_yaw_rad))
    st[2] = float(math.sin(rel_yaw_rad))
    st[3] = float(sdk_state.get("imu_pitch", 0.0))
    st[4] = float(sdk_state.get("imu_roll", 0.0))
    st[5] = 0.0  # ZERO ROUTE PRIVILEGE
    st[6] = 0.0  # ZERO ROUTE PRIVILEGE
    st[7] = float(sdk_state.get("reported_vx", mc_vel[0] if len(mc_vel) > 0 else 0.0))
    st[8] = 0.0  # body vy strictly 0
    st[9] = float(sdk_state.get("reported_wz", sdk_state.get("imu_gz", 0.0)))
    st[10] = float(np.clip(prev_act_vx, -1.0, 1.0))
    st[11] = float(np.clip(prev_act_wz, -1.0, 1.0))
    st[12] = float(steep_flag)
    return st


def run_live_node(args: argparse.Namespace) -> None:
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import CompressedImage, PointCloud2
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    cfg_path = Path(args.config).resolve()
    base_dir = cfg_path.parent.parent
    cfg = yaml.safe_load(cfg_path.read_text())

    rclpy.init()

    class M1DreamerNavNode(Node):
        def __init__(self):
            super().__init__("m1_dreamer_nav_node")
            self.cfg = cfg
            self.enable_motion = bool(args.enable_motion)
            self.target_mode = args.mode  # "stair" | "walk"
            self.active_task = False
            self.task_deadline = 0.0
            self.max_task_s = float(cfg["control"].get("max_task_seconds", 120.0))
            self.hz = float(cfg["control"].get("hz", 5.0))
            self.rgb_size = int(cfg["policy"].get("rgb_size", 64))
            self.max_age_s = float(cfg["safety"].get("sensor_max_age_s", 0.60))

            self.bev_builder = DualAiryBevBuilder(
                cfg["bev"], calib_yaml=cfg["ros"].get("calibration_yaml")
            )
            anti = cfg.get("anti_stuck", {})
            self.stagnation = OnboardStagnationTracker(
                progress_threshold_m=float(anti.get("progress_threshold_m", 0.12)),
                scale_s=float(anti.get("stagnation_scale_s", 10.0)),
                clip_s=float(anti.get("stagnation_clip_s", 20.0)),
            )
            self.safety = SafetyAndAntiStuckController(cfg)
            self.policy, self.policy_label = create_policy(cfg, base_dir)
            self.get_logger().info(
                f"M1 Dreamer Nav ready | policy={self.policy_label} | "
                f"motion={'ENABLED' if self.enable_motion else 'DRY_RUN'} | mode={self.target_mode}"
            )

            self.front_xyz: Optional[np.ndarray] = None
            self.rear_xyz: Optional[np.ndarray] = None
            self.front_rgb: Optional[np.ndarray] = None
            self.odom_xy: Optional[np.ndarray] = None
            self.lidar_t = -1e9
            self.rgb_t = -1e9
            self.last_vx = 0.0
            self.last_wz = 0.0
            self.last_act_vx = 0.0
            self.last_act_wz = 0.0
            self.odo_dist_m = 0.75
            self.init_yaw: Optional[float] = None
            self.last_step_t = time.monotonic()

            sensor_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=2,
            )
            self.create_subscription(
                PointCloud2, cfg["ros"]["front_lidar_topic"], self._on_front_lidar, sensor_qos
            )
            self.create_subscription(
                PointCloud2, cfg["ros"]["rear_lidar_topic"], self._on_rear_lidar, sensor_qos
            )
            self.create_subscription(
                CompressedImage, cfg["ros"]["front_image_topic"], self._on_front_image, sensor_qos
            )
            self.create_subscription(
                PoseStamped, cfg["ros"]["odom_topic"], self._on_odom, sensor_qos
            )

            self.status_pub = self.create_publisher(String, "/m1_dreamer/status", 10)
            self.create_service(Trigger, "/m1_dreamer/start", self._srv_start)
            self.create_service(Trigger, "/m1_dreamer/pause", self._srv_pause)
            self.create_service(Trigger, "/m1_dreamer/stop", self._srv_stop)

            self.rtsp = RtspFrontCamera(cfg["ros"]["rtsp_front_url"]) if args.rtsp_fallback else None
            self.sdk: Optional[M1SdkBridgeClient] = None
            if self.enable_motion:
                rob = cfg["robot"]
                bridge_bin = Path(rob["sdk_bridge_bin"])
                if not bridge_bin.is_absolute():
                    bridge_bin = base_dir / bridge_bin
                log_dir = base_dir / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                self.sdk = M1SdkBridgeClient(
                    executable=str(bridge_bin),
                    log_path=str(log_dir / "sdk_bridge.log"),
                    ip=rob["sdk_ip"],
                    port=rob["sdk_port"],
                    max_vx_fwd=float(cfg["control"]["max_vx_forward"]),
                    max_vx_rev=float(cfg["control"]["max_vx_reverse"]),
                    max_wz=float(cfg["control"]["max_wz"]),
                    watchdog_ms=int(rob["watchdog_ms"]),
                    imu_hz=int(rob["imu_hz"]),
                    use_move_velocity=bool(rob.get("use_move_velocity", True)),
                )

            self.timer = self.create_timer(1.0 / self.hz, self._tick)

        def _on_front_lidar(self, msg: PointCloud2) -> None:
            self.front_xyz = pointcloud2_to_xyz(msg)
            self.lidar_t = time.monotonic()

        def _on_rear_lidar(self, msg: PointCloud2) -> None:
            self.rear_xyz = pointcloud2_to_xyz(msg)
            if self.lidar_t < 0:
                self.lidar_t = time.monotonic()

        def _on_front_image(self, msg: CompressedImage) -> None:
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is not None:
                self.front_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.rgb_t = time.monotonic()

        def _on_odom(self, msg: PoseStamped) -> None:
            p = msg.pose.position
            self.odom_xy = np.array([p.x, p.y], dtype=np.float64)

        def _srv_start(self, _req, resp):
            if not self.enable_motion or self.sdk is None:
                resp.success = False
                resp.message = "Running in observe (--dry-run) mode; restart with --enable-motion."
                return resp
            snap = self.sdk.snapshot()
            if not snap.get("usable"):
                resp.success = False
                resp.message = f"SDK not usable: ready={snap.get('ready')} tilt_ok={snap.get('tilt_ok')} motion={snap.get('motion')}"
                return resp
            tok = self.sdk.claim()
            self.sdk.wait_result(tok, 0.5)
            time.sleep(0.15)
            if self.target_mode == "stair":
                tok_m = self.sdk.enter_stair_mode()
                self.sdk.wait_result(tok_m, 0.8)
            self.policy.reset()
            self.safety.reset()
            self.stagnation.reset()
            self.odo_dist_m = 0.75
            self.init_yaw = float(snap.get("imu_yaw", 0.0))
            self.last_act_vx = 0.0
            self.last_act_wz = 0.0
            self.active_task = True
            self.task_deadline = time.monotonic() + self.max_task_s
            resp.success = True
            resp.message = f"Started M1 DreamerV3 task ({self.target_mode}) for {self.max_task_s:.0f}s."
            return resp

        def _srv_pause(self, _req, resp):
            self.active_task = False
            if self.sdk:
                self.sdk.zero()
            resp.success = True
            resp.message = "Paused; zero velocity requested."
            return resp

        def _srv_stop(self, _req, resp):
            self.active_task = False
            if self.sdk:
                self.sdk.zero()
                self.sdk.release()
            resp.success = True
            resp.message = "Stopped; zero velocity and control release requested."
            return resp

        def _tick(self) -> None:
            now = time.monotonic()
            dt = max(1e-3, now - self.last_step_t)
            self.last_step_t = now

            rgb_src = self.front_rgb
            rgb_age = now - self.rgb_t
            if (rgb_src is None or rgb_age > self.max_age_s) and self.rtsp is not None:
                rtsp_img, rtsp_t = self.rtsp.latest()
                if rtsp_img is not None:
                    rgb_src = rtsp_img
                    rgb_age = now - rtsp_t

            if rgb_src is not None:
                rgb64 = cv2.resize(rgb_src, (self.rgb_size, self.rgb_size), interpolation=cv2.INTER_AREA)
            else:
                rgb64 = np.zeros((self.rgb_size, self.rgb_size, 3), dtype=np.uint8)

            lidar_age = now - self.lidar_t
            sensor_fresh = lidar_age <= self.max_age_s and (self.front_xyz is not None or self.rear_xyz is not None)

            bev_geo, bev_aux, metrics = self.bev_builder.build(
                self.front_xyz, self.rear_xyz, now_s=now
            )
            sdk_snap = self.sdk.snapshot() if self.sdk else {}
            odom_xy = self.odom_xy
            if odom_xy is None and "mc_pos" in sdk_snap:
                odom_xy = np.asarray(sdk_snap["mc_pos"][:2], dtype=np.float64)

            body_vx = float(sdk_snap.get("reported_vx", 0.0))
            if body_vx > 0.02:
                self.odo_dist_m += min(body_vx * dt, 0.60)
            imu_yaw = float(sdk_snap.get("imu_yaw", 0.0))
            if self.init_yaw is None:
                self.init_yaw = imu_yaw
            rel_yaw = imu_yaw - self.init_yaw
            imu_pitch = float(sdk_snap.get("imu_pitch", 0.0))
            steep_flag = float(metrics.front_steep_rise_m > 0.143 or abs(imu_pitch) > 0.140 or metrics.known_ratio < 0.28)

            stag_s, _stag_feat = self.stagnation.update(
                now, odom_xy=odom_xy, body_vx=body_vx, dt=dt
            )
            state13 = build_proprio_state_13d(
                sdk_snap,
                odo_dist_m=self.odo_dist_m,
                rel_yaw_rad=rel_yaw,
                prev_act_vx=self.last_act_vx,
                prev_act_wz=self.last_act_wz,
                steep_flag=steep_flag,
            )

            raw_vx, raw_wz = self.policy.act(rgb64, bev_geo, bev_aux, state13, metrics)
            decision = self.safety.step(
                raw_vx=raw_vx,
                raw_wz=raw_wz,
                roll=float(sdk_snap.get("imu_roll", 0.0)),
                pitch=imu_pitch,
                metrics=metrics,
                stagnation_s=stag_s,
                now_s=now,
                dt=dt,
                sensor_fresh=sensor_fresh,
            )
            self.last_vx, self.last_wz = decision.vx, decision.wz
            max_fwd = max(float(self.cfg["control"]["max_vx_forward"]), 1e-3)
            max_wz = max(float(self.cfg["control"]["max_wz"]), 1e-3)
            self.last_act_vx = float(np.clip(decision.vx / max_fwd, -1.0, 1.0))
            self.last_act_wz = float(np.clip(decision.wz / max_wz, -1.0, 1.0))

            if self.active_task and self.sdk is not None:
                if now >= self.task_deadline or not sdk_snap.get("usable"):
                    self.active_task = False
                    self.sdk.zero()
                    self.sdk.release()
                else:
                    self.sdk.move(decision.vx, decision.wz)

            status = {
                "policy": self.policy_label,
                "active_task": self.active_task,
                "enable_motion": self.enable_motion,
                "mode": decision.mode,
                "reason": decision.reason,
                "raw_vx": round(raw_vx, 3),
                "raw_wz": round(raw_wz, 3),
                "cmd_vx": round(decision.vx, 3),
                "cmd_wz": round(decision.wz, 3),
                "front_clear_m": round(metrics.front_clearance_m, 2),
                "rear_clear_m": round(metrics.rear_clearance_m, 2),
                "steep_rise_m": round(metrics.front_steep_rise_m, 3),
                "stagnation_s": round(stag_s, 2),
                "lidar_age_s": round(lidar_age, 3),
                "rgb_age_s": round(rgb_age, 3),
                "sdk_usable": bool(sdk_snap.get("usable", False)),
                "sdk_motion": sdk_snap.get("motion", -1),
            }
            msg = String()
            msg.data = json.dumps(status)
            self.status_pub.publish(msg)

        def shutdown(self) -> None:
            if self.rtsp:
                self.rtsp.close()
            if self.sdk:
                self.sdk.close()

    node = M1DreamerNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="M1 DreamerV3 Real-Robot Navigation Node")
    ap.add_argument("--config", default="config/m1_dreamer_stair.yaml")
    ap.add_argument("--enable-motion", action="store_true", help="Connect to M1 SDK (still requires /m1_dreamer/start)")
    ap.add_argument("--mode", choices=["stair", "walk"], default="stair")
    ap.add_argument("--rtsp-fallback", action="store_true", help="Fallback to RTSP front camera when ROS2 topic absent")
    args = ap.parse_args()
    run_live_node(args)


if __name__ == "__main__":
    main()
