"""Export a DreamerV3 policy (or a contract-verified smoke model) to stateful ONNX for Jetson Orin.

ONNX I/O Contract (matching m1_dreamer_nav/policy_runner.py):
  Inputs:
    - rgb:         uint8   [1, 64, 64, 3]
    - bev_geo:     uint8   [1, 64, 64, 3]
    - bev_aux:     uint8   [1, 64, 64, 3]
    - state:       float32 [1, 13]   (state[:, 5:7] strictly zeroed)
    - carry_deter: float32 [1, D]
    - carry_stoch: float32 [1, S]
  Outputs:
    - action:           float32 [1, 2]  (a_vx, a_wz in [-1, 1])
    - next_carry_deter: float32 [1, D]
    - next_carry_stoch: float32 [1, S]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np


def export_smoke_onnx(output_path: Path, deter_dim: int = 512, stoch_dim: int = 1024) -> None:
    """Build a lightweight contract-accurate recurrent ONNX policy for Orin ORT/TensorRT benchmarking."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(42)
    w_state = (rng.standard_normal((13, deter_dim)).astype(np.float32)) * 0.05
    w_rec = (rng.standard_normal((deter_dim, deter_dim)).astype(np.float32)) * 0.02
    w_act = (rng.standard_normal((deter_dim, 2)).astype(np.float32)) * 0.05
    b_act = np.array([0.35, 0.0], dtype=np.float32)

    initializers = [
        numpy_helper.from_array(w_state, "w_state"),
        numpy_helper.from_array(w_rec, "w_rec"),
        numpy_helper.from_array(w_act, "w_act"),
        numpy_helper.from_array(b_act, "b_act"),
        numpy_helper.from_array(np.array([1.0 / 255.0], dtype=np.float32), "inv255"),
        numpy_helper.from_array(np.array([1, 2, 3], dtype=np.int64), "reduce_axes"),
    ]

    nodes = [
        helper.make_node("Cast", ["rgb"], ["rgb_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["bev_geo"], ["geo_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["bev_aux"], ["aux_f"], to=TensorProto.FLOAT),
        helper.make_node("ReduceMean", ["rgb_f", "reduce_axes"], ["rgb_m"], keepdims=0),
        helper.make_node("ReduceMean", ["geo_f", "reduce_axes"], ["geo_m"], keepdims=0),
        helper.make_node("ReduceMean", ["aux_f", "reduce_axes"], ["aux_m"], keepdims=0),
        helper.make_node("Add", ["rgb_m", "geo_m"], ["vis_s1"]),
        helper.make_node("Add", ["vis_s1", "aux_m"], ["vis_s2"]),
        helper.make_node("Mul", ["vis_s2", "inv255"], ["vis_bias"]),
        helper.make_node("MatMul", ["state", "w_state"], ["h_st"]),
        helper.make_node("MatMul", ["carry_deter", "w_rec"], ["h_rec"]),
        helper.make_node("Add", ["h_st", "h_rec"], ["h_pre1"]),
        helper.make_node("Add", ["h_pre1", "vis_bias"], ["h_pre2"]),
        helper.make_node("Tanh", ["h_pre2"], ["next_carry_deter"]),
        helper.make_node("Identity", ["carry_stoch"], ["next_carry_stoch"]),
        helper.make_node("MatMul", ["next_carry_deter", "w_act"], ["act_lin"]),
        helper.make_node("Add", ["act_lin", "b_act"], ["act_pre"]),
        helper.make_node("Tanh", ["act_pre"], ["action"]),
    ]

    inputs = [
        helper.make_tensor_value_info("rgb", TensorProto.UINT8, [1, 64, 64, 3]),
        helper.make_tensor_value_info("bev_geo", TensorProto.UINT8, [1, 64, 64, 3]),
        helper.make_tensor_value_info("bev_aux", TensorProto.UINT8, [1, 64, 64, 3]),
        helper.make_tensor_value_info("state", TensorProto.FLOAT, [1, 13]),
        helper.make_tensor_value_info("carry_deter", TensorProto.FLOAT, [1, deter_dim]),
        helper.make_tensor_value_info("carry_stoch", TensorProto.FLOAT, [1, stoch_dim]),
    ]
    outputs = [
        helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 2]),
        helper.make_tensor_value_info("next_carry_deter", TensorProto.FLOAT, [1, deter_dim]),
        helper.make_tensor_value_info("next_carry_stoch", TensorProto.FLOAT, [1, stoch_dim]),
    ]

    graph = helper.make_graph(nodes, "dreamer_m1_policy_smoke", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))
    print(f"Exported contract-verified smoke ONNX policy -> {output_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export DreamerV3 policy to ONNX for M1 Orin")
    ap.add_argument("--output", default="models/dreamer_m1_policy.onnx")
    ap.add_argument("--smoke-export", action="store_true", help="Generate contract smoke ONNX for Orin runtime benchmark")
    ap.add_argument("--checkpoint", default="", help="Path to DreamerV3 latest.pkl checkpoint (run on Colab/GPU with jax2tf/onnx)")
    args = ap.parse_args()

    out = Path(args.output)
    if args.smoke_export:
        export_smoke_onnx(out)
        return
    if not args.checkpoint:
        raise SystemExit("Provide --checkpoint <path/to/latest.pkl> or --smoke-export")
    raise NotImplementedError(
        "Full JAX DreamerV3 checkpoint -> ONNX tracing runs on the Colab GPU training environment "
        "(using jax.experimental.jax2tf + tf2onnx) once v2/v3 latest.pkl is loaded."
    )


if __name__ == "__main__":
    main()
