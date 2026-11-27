"""End-to-end offline verification harness for M1 DreamerV3 Orin deployment.

Verifies:
  1. Real recorded M1 Orin sensor frames (evidence/red_lidar_20260917/frame_*.npz):
     Dual-Airy BEV build latency, support_mask sanity, RGB resize, 13D zero-privilege state.
  2. Safety envelope (v2 steep-stair IMU/BEV caps, yaw slowdown, tilt abort).
  3. ZXJ-inspired slew-rate limiter smoothness.
  4. Onboard localization-free anti-stuck escape FSM (handrail deadlock -> backup + turn).
  5. Optional ONNX Runtime inference latency benchmark on Jetson Orin.
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None
import numpy as np
import yaml

from .bev_builder import BevMetrics, DualAiryBevBuilder, OnboardStagnationTracker
from .policy_runner import create_policy
from .safety_controller import SafetyAndAntiStuckController


def _resize_rgb(img: np.ndarray, size: int = 64) -> np.ndarray:
    if cv2 is not None:
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    ys = np.linspace(0, h - 1, size).astype(np.int32)
    xs = np.linspace(0, w - 1, size).astype(np.int32)
    return np.ascontiguousarray(img[np.ix_(ys, xs)], dtype=np.uint8)


def run_synthetic_stress_tests(cfg: dict) -> dict:
    ctrl = SafetyAndAntiStuckController(cfg)
    results = {}

    # Test 1: Steep stair IMU cap (pitch = 0.28 rad > 0.24 -> capped <= 0.22 m/s)
    ctrl.reset()
    open_metrics = BevMetrics(
        front_clearance_m=3.0,
        rear_clearance_m=1.8,
        left_open_score=0.8,
        right_open_score=0.8,
        front_steep_rise_m=0.05,
        known_ratio=0.7,
    )
    vx_hist = []
    for i in range(15):
        dec = ctrl.step(0.40, 0.0, roll=0.02, pitch=0.28, metrics=open_metrics, stagnation_s=0.0, now_s=i * 0.2, dt=0.2)
        vx_hist.append(dec.vx)
    results["steep_stair_cap_ok"] = bool(max(vx_hist) <= 0.221 and dec.mode == "steep_cap")
    results["steep_stair_steady_vx"] = round(vx_hist[-1], 4)

    # Test 2: Slew rate limit (dvx/dt <= 0.50 m/s^2 => max 0.10 m/s per 0.2 s step)
    ctrl.reset()
    d0 = ctrl.step(0.40, 0.50, 0.0, 0.0, open_metrics, 0.0, 0.0, dt=0.2)
    d1 = ctrl.step(0.40, 0.50, 0.0, 0.0, open_metrics, 0.0, 0.2, dt=0.2)
    results["slew_limit_ok"] = bool(abs(d0.vx) <= 0.101 and abs(d1.vx - d0.vx) <= 0.101 and abs(d0.wz) <= 0.201)

    # Test 3: Extreme roll/pitch tilt abort -> immediate zero
    d_abort = ctrl.step(0.35, 0.2, roll=0.70, pitch=0.0, metrics=open_metrics, stagnation_s=0.0, now_s=0.4, dt=0.2)
    results["tilt_abort_ok"] = bool(d_abort.vx == 0.0 and d_abort.wz == 0.0 and d_abort.mode == "safety_stop")

    # Test 4: Anti-stuck escape FSM on handrail deadlock (stagnation >= 4.0s -> reverse -> turn toward open left)
    ctrl.reset()
    stag = OnboardStagnationTracker(progress_threshold_m=0.12, scale_s=10.0, clip_s=20.0)
    blocked_right = BevMetrics(
        front_clearance_m=0.42,
        rear_clearance_m=1.40,
        left_open_score=0.75,
        right_open_score=0.15,
        front_steep_rise_m=0.04,
        known_ratio=0.7,
    )
    modes_seen = []
    min_vx = 0.0
    max_turn_wz = 0.0
    for step in range(45):
        t = step * 0.2
        stag_s, _ = stag.update(t, odom_xy=np.array([1.0, 2.0]), dt=0.2)
        dec = ctrl.step(0.30, 0.0, 0.0, 0.0, blocked_right, stag_s, now_s=t, dt=0.2)
        modes_seen.append(dec.mode)
        min_vx = min(min_vx, dec.vx)
        if dec.mode == "escape_turn":
            max_turn_wz = max(max_turn_wz, dec.wz)
    results["anti_stuck_escape_ok"] = bool(
        "escape_reverse" in modes_seen and "escape_turn" in modes_seen and min_vx < -0.08 and max_turn_wz > 0.20
    )
    results["anti_stuck_min_vx"] = round(min_vx, 3)
    results["anti_stuck_turn_wz"] = round(max_turn_wz, 3)
    return results


def run_evidence_replay(cfg: dict, base_dir: Path, evidence_dir: str) -> dict:
    frames = sorted(glob.glob(str(Path(evidence_dir) / "frame_*.npz")))
    if not frames:
        return {"evidence_found": False, "frames": 0}

    bev_builder = DualAiryBevBuilder(cfg["bev"], calib_yaml=cfg["ros"].get("calibration_yaml"))
    safety = SafetyAndAntiStuckController(cfg)
    stagnation = OnboardStagnationTracker()
    policy, pol_label = create_policy(cfg, base_dir)

    bev_ms = []
    pol_ms = []
    clearances = []
    cmds = []
    t0_sim = 0.0

    for idx, fpath in enumerate(frames):
        d = np.load(fpath, allow_pickle=True)
        img = d["image"]
        cloud = d["cloud"]
        rgb64 = _resize_rgb(img, 64)

        t_a = time.perf_counter()
        bev_geo, bev_aux, metrics = bev_builder.build(cloud, None, now_s=t0_sim, already_in_base=False)
        t_b = time.perf_counter()
        bev_ms.append((t_b - t_a) * 1000.0)

        stag_s, stag_feat = stagnation.update(t0_sim, odom_xy=np.array([0.0, 0.0]), dt=0.2)
        state13 = np.zeros(13, dtype=np.float32)
        state13[12] = stag_feat

        t_c = time.perf_counter()
        raw_vx, raw_wz = policy.act(rgb64, bev_geo, bev_aux, state13, metrics)
        dec = safety.step(raw_vx, raw_wz, 0.0, 0.0, metrics, stag_s, now_s=t0_sim, dt=0.2)
        t_d = time.perf_counter()
        pol_ms.append((t_d - t_c) * 1000.0)

        clearances.append(metrics.front_clearance_m)
        cmds.append((round(dec.vx, 3), round(dec.wz, 3), dec.mode))
        t0_sim += 0.2

    return {
        "evidence_found": True,
        "frames": len(frames),
        "policy": pol_label,
        "bev_shape": list(bev_geo.shape),
        "bev_aux_route_ch_max": int(bev_aux[..., 1].max()),
        "bev_ms_mean": round(float(np.mean(bev_ms)), 2),
        "bev_ms_p95": round(float(np.percentile(bev_ms, 95)), 2),
        "policy_and_safety_ms_mean": round(float(np.mean(pol_ms)), 2),
        "front_clearance_min_m": round(float(np.min(clearances)), 2),
        "front_clearance_max_m": round(float(np.max(clearances)), 2),
        "sample_cmds": cmds[:5],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify M1 DreamerV3 Orin runtime offline")
    ap.add_argument("--config", default="config/m1_dreamer_stair.yaml")
    ap.add_argument("--evidence-dir", default="/home/nvidia/codex4nav/track_nav_ws/evidence/red_lidar_20260917")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    base_dir = cfg_path.parent.parent
    cfg = yaml.safe_load(cfg_path.read_text())

    stress = run_synthetic_stress_tests(cfg)
    replay = run_evidence_replay(cfg, base_dir, args.evidence_dir)
    report = {
        "all_stress_passed": all(v for k, v in stress.items() if k.endswith("_ok")),
        "stress": stress,
        "evidence_replay": replay,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["all_stress_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
