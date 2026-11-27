"""DreamerV3 ONNX/TensorRT policy runner + pure-BEV reactive fallback for Jetson Orin."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .bev_builder import BevMetrics


class BevReactiveFallbackPolicy:
    """Zero-privilege pure-BEV corridor follower used as safety fallback or smoke baseline."""

    def __init__(self, max_vx: float = 0.30, max_wz: float = 0.45):
        self.max_vx = float(max_vx)
        self.max_wz = float(max_wz)

    def reset(self) -> None:
        pass

    def act(
        self,
        rgb: np.ndarray,
        bev_geo: np.ndarray,
        bev_aux: np.ndarray,
        state: np.ndarray,
        metrics: BevMetrics,
    ) -> Tuple[float, float]:
        # Steer gently toward the more open half of the BEV support corridor
        diff = float(metrics.left_open_score - metrics.right_open_score)
        wz = float(np.clip(1.2 * diff, -self.max_wz, self.max_wz))
        clear_scale = float(np.clip((metrics.front_clearance_m - 0.45) / 1.5, 0.0, 1.0))
        vx = self.max_vx * clear_scale
        return vx, wz


class DreamerOnnxPolicy:
    """Stateful DreamerV3 ONNX policy runner (rgb + bev_geo + bev_aux + state + recurrent carry)."""

    def __init__(self, onnx_path: str, max_vx_fwd: float = 0.40, max_vx_rev: float = 0.18, max_wz: float = 0.55):
        try:
            import onnxruntime as ort
        except ImportError:
            import sys
            ver = f"{sys.version_info.major}.{sys.version_info.minor}"
            for cand in (
                Path.home() / "m1_venv" / "lib" / f"python{ver}" / "site-packages",
                Path.home() / "m1_venv" / "lib64" / f"python{ver}" / "site-packages",
            ):
                if cand.is_dir() and str(cand) not in sys.path:
                    sys.path.append(str(cand))
            import onnxruntime as ort

        self.onnx_path = str(onnx_path)
        self.max_vx_fwd = float(max_vx_fwd)
        self.max_vx_rev = float(max_vx_rev)
        self.max_wz = float(max_wz)

        avail = ort.get_available_providers()
        providers = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(self.onnx_path, sess_options=sess_opts, providers=providers)
        self.providers_used = self.session.get_providers()

        self.input_meta = {inp.name: inp for inp in self.session.get_inputs()}
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.carry_names = [n for n in self.input_meta if n.startswith("carry_")]
        self.carry: dict[str, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self.carry = {}
        for name in self.carry_names:
            meta = self.input_meta[name]
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in meta.shape]
            self.carry[name] = np.zeros(shape, dtype=np.float32)
        self._is_first = True

    def act(
        self,
        rgb: np.ndarray,
        bev_geo: np.ndarray,
        bev_aux: np.ndarray,
        state: np.ndarray,
        metrics: Optional[BevMetrics] = None,
    ) -> Tuple[float, float]:
        # Strictly enforce zero route privilege on state[5:7]
        st = np.asarray(state, dtype=np.float32).copy().reshape(1, -1)
        if st.shape[1] >= 7:
            st[:, 5:7] = 0.0

        feed = {}
        if "rgb" in self.input_meta:
            feed["rgb"] = np.asarray(rgb, dtype=np.uint8)[None]
        if "bev_geo" in self.input_meta:
            feed["bev_geo"] = np.asarray(bev_geo, dtype=np.uint8)[None]
        if "bev_aux" in self.input_meta:
            feed["bev_aux"] = np.asarray(bev_aux, dtype=np.uint8)[None]
        if "state" in self.input_meta:
            feed["state"] = st
        if "is_first" in self.input_meta:
            feed["is_first"] = np.array([1.0 if self._is_first else 0.0], dtype=np.float32)
        feed.update(self.carry)

        outputs = self.session.run(self.output_names, feed)
        out_map = dict(zip(self.output_names, outputs))
        self._is_first = False

        # Update recurrent carry tensors
        for name in self.carry_names:
            next_name = "next_" + name
            if next_name in out_map:
                self.carry[name] = out_map[next_name]

        action = np.asarray(out_map["action"], dtype=np.float32).reshape(-1)
        a_vx = float(np.clip(action[0], -1.0, 1.0))
        a_wz = float(np.clip(action[1], -1.0, 1.0))
        # Exact v2/v3.1 linear forward action curve (matching matrix_3dgs_worker.py);
        # reverse deadlock escape is handled by the pure-onboard SafetyAndAntiStuckController.
        vx = ((a_vx + 1.0) * 0.5) * self.max_vx_fwd
        wz = a_wz * self.max_wz
        return vx, wz


def create_policy(cfg: dict, base_dir: Path):
    pol_cfg = cfg.get("policy", {})
    ctrl = cfg.get("control", {})
    backend = pol_cfg.get("backend", "auto")
    onnx_rel = pol_cfg.get("onnx_model_path", "models/dreamer_m1_policy.onnx")
    onnx_path = Path(onnx_rel) if Path(onnx_rel).is_absolute() else (base_dir / onnx_rel)

    if backend in ("onnx", "auto") and onnx_path.is_file():
        return (
            DreamerOnnxPolicy(
                str(onnx_path),
                max_vx_fwd=float(ctrl.get("max_vx_forward", 0.40)),
                max_vx_rev=float(ctrl.get("max_vx_reverse", 0.18)),
                max_wz=float(ctrl.get("max_wz", 0.55)),
            ),
            f"onnx({onnx_path.name})",
        )
    if backend == "onnx":
        raise FileNotFoundError(f"ONNX policy requested but not found: {onnx_path}")
    return (
        BevReactiveFallbackPolicy(
            max_vx=min(0.30, float(ctrl.get("max_vx_forward", 0.40))),
            max_wz=float(ctrl.get("max_wz", 0.55)),
        ),
        "bev_reactive_fallback",
    )
