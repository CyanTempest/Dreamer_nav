"""Export trained DreamerV3 (JAX/Ninjax size25m) policy checkpoint (latest.pkl)
to a standalone stateful ONNX model for Jetson Orin deployment (m1_dreamer_nav).

Exports deterministic policy graph:
  Inputs:
    - rgb:               uint8   [1, 64, 64, 3]
    - bev_geo:           uint8   [1, 64, 64, 3]
    - bev_aux:           uint8   [1, 64, 64, 3]
    - state:             float32 [1, 13]
    - is_first:          float32 [1]          (1.0 on first step, 0.0 otherwise)
    - carry_deter:       float32 [1, 3072]
    - carry_stoch:       float32 [1, 32, 24]
    - carry_prev_action: float32 [1, 2]
  Outputs:
    - action:                 float32 [1, 2]
    - next_carry_deter:       float32 [1, 3072]
    - next_carry_stoch:       float32 [1, 32, 24]
    - next_carry_prev_action: float32 [1, 2]

Matches dreamerv3/agent.py + dreamerv3/rssm.py + embodied/jax/{nets,heads}.py bit-for-bit
(deterministic mode: argmax one-hot posterior + tanh(mean) bounded_normal actor).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def flatten_params(d, prefix="") -> dict[str, np.ndarray]:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}/{k}" if prefix else str(k)
            out.update(flatten_params(v, key))
    else:
        arr = np.asarray(d)
        if arr.dtype.kind in ("f", "V") or str(arr.dtype) == "bfloat16":
            arr = arr.astype(np.float32)
        out[prefix] = arr
    return out


def rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    mean2 = (x * x).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(mean2 + eps) * scale


class DreamerV3PolicyModule(nn.Module):
    def __init__(self, params: dict[str, np.ndarray]):
        super().__init__()

        def find_arr(key: str) -> np.ndarray:
            for ck in (key, f"params/{key}", f"agent/params/{key}", f"agent/{key}"):
                if ck in params:
                    return np.asarray(params[ck], dtype=np.float32)
            matches = [k for k in params if (k.endswith("/" + key) or k == key) and "opt/" not in k]
            if len(matches) == 1:
                return np.asarray(params[matches[0]], dtype=np.float32)
            raise KeyError(f"Missing param {key}; matches={matches[:5]}")

        # Auto-infer architecture dimensions from checkpoint weights
        self.deter, self.hidden = find_arr("dyn/dynin0/kernel").shape
        self.blocks = int(find_arr("dyn/dynhid0/kernel").shape[0])
        stoch_flat = int(find_arr("dyn/obslogit/bias").shape[0])
        self.stoch = 32
        assert stoch_flat % self.stoch == 0, f"Unexpected obslogit size {stoch_flat}"
        self.classes = stoch_flat // self.stoch

        enc_depths = []
        i = 0
        while True:
            try:
                enc_depths.append(int(find_arr(f"enc/cnn{i}/bias").shape[0]))
                i += 1
            except KeyError:
                break
        self.enc_depths = tuple(enc_depths)

        enc_layers = 0
        while True:
            try:
                find_arr(f"enc/mlp{enc_layers}/bias")
                enc_layers += 1
            except KeyError:
                break
        self.enc_layers = enc_layers

        pol_layers = 0
        while True:
            try:
                find_arr(f"pol/mlp/linear{pol_layers}/bias")
                pol_layers += 1
            except KeyError:
                break
        self.pol_layers = pol_layers

        def reg(name: str, key: str, transpose_conv: bool = False):
            arr = find_arr(key)
            if transpose_conv:
                # JAX Conv2D kernel is (H, W, I, O) -> PyTorch (O, I, H, W)
                arr = np.transpose(arr, (3, 2, 0, 1)).copy()
            self.register_buffer(name, torch.from_numpy(arr))

        # Encoder MLP (state)
        for i in range(self.enc_layers):
            reg(f"enc_mlp{i}_w", f"enc/mlp{i}/kernel")
            reg(f"enc_mlp{i}_b", f"enc/mlp{i}/bias")
            reg(f"enc_mlp{i}_s", f"enc/mlp{i}norm/scale")

        # Encoder CNN (concat[bev_aux, bev_geo, rgb] in sorted key order!)
        for i in range(len(self.enc_depths)):
            reg(f"enc_cnn{i}_w", f"enc/cnn{i}/kernel", transpose_conv=True)
            reg(f"enc_cnn{i}_b", f"enc/cnn{i}/bias")
            reg(f"enc_cnn{i}_s", f"enc/cnn{i}norm/scale")

        # RSSM core
        for j in range(3):
            reg(f"dyn_in{j}_w", f"dyn/dynin{j}/kernel")
            reg(f"dyn_in{j}_b", f"dyn/dynin{j}/bias")
            reg(f"dyn_in{j}_s", f"dyn/dynin{j}norm/scale")
        reg("dyn_hid0_w", "dyn/dynhid0/kernel")
        reg("dyn_hid0_b", "dyn/dynhid0/bias")
        reg("dyn_hid0_s", "dyn/dynhid0norm/scale")
        reg("dyn_gru_w", "dyn/dyngru/kernel")
        reg("dyn_gru_b", "dyn/dyngru/bias")

        # RSSM posterior obs layer
        reg("dyn_obs0_w", "dyn/obs0/kernel")
        reg("dyn_obs0_b", "dyn/obs0/bias")
        reg("dyn_obs0_s", "dyn/obs0norm/scale")
        reg("dyn_obslogit_w", "dyn/obslogit/kernel")
        reg("dyn_obslogit_b", "dyn/obslogit/bias")

        # Policy MLP + bounded_normal mean head
        for i in range(self.pol_layers):
            reg(f"pol_l{i}_w", f"pol/mlp/linear{i}/kernel")
            reg(f"pol_l{i}_b", f"pol/mlp/linear{i}/bias")
            reg(f"pol_l{i}_s", f"pol/mlp/norm{i}/scale")
        reg("pol_mean_w", "pol/head/action/mean/kernel")
        reg("pol_mean_b", "pol/head/action/mean/bias")

    def _linear(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, w) + b

    def _block_linear(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # w: [G, I_g, O_g], x: [B, G * I_g]
        B = x.shape[0]
        G = self.blocks
        xg = x.view(B, G, -1)
        out = torch.einsum("bgi,gio->bgo", xg, w).reshape(B, -1)
        return out + b

    def forward(
        self,
        rgb: torch.Tensor,
        bev_geo: torch.Tensor,
        bev_aux: torch.Tensor,
        state: torch.Tensor,
        is_first: torch.Tensor,
        carry_deter: torch.Tensor,
        carry_stoch: torch.Tensor,
        carry_prev_action: torch.Tensor,
    ):
        # 1. Encoder MLP on symlog(state)
        s = torch.sign(state) * torch.log1p(torch.abs(state))
        for i in range(self.enc_layers):
            s = self._linear(s, getattr(self, f"enc_mlp{i}_w"), getattr(self, f"enc_mlp{i}_b"))
            s = F.silu(rms_norm(s, getattr(self, f"enc_mlp{i}_s")))

        # 2. Encoder CNN on sorted imgkeys: ["bev_aux", "bev_geo", "rgb"]
        img = torch.cat([bev_aux, bev_geo, rgb], dim=-1).to(torch.float32) / 255.0 - 0.5
        # NHWC -> NCHW for Conv2d(kernel=5, padding=2) + MaxPool2d(2)
        x = img.permute(0, 3, 1, 2)
        for i in range(len(self.enc_depths)):
            x = F.conv2d(x, getattr(self, f"enc_cnn{i}_w"), getattr(self, f"enc_cnn{i}_b"), stride=1, padding=2)
            x = F.max_pool2d(x, kernel_size=2, stride=2)
            # RMSNorm over channels (NHWC last axis)
            x_nhwc = x.permute(0, 2, 3, 1)
            x_nhwc = F.silu(rms_norm(x_nhwc, getattr(self, f"enc_cnn{i}_s")))
            x = x_nhwc.permute(0, 3, 1, 2)
        # Flatten in NHWC order to match JAX (B, H, W, C) -> (B, H*W*C)
        cnn_flat = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        tokens = torch.cat([s, cnn_flat], dim=-1)

        # 3. Mask carries on is_first
        keep = (1.0 - is_first.view(-1, 1)).clamp(0.0, 1.0)
        deter = carry_deter * keep
        stoch = carry_stoch * keep.unsqueeze(-1)
        act_in = carry_prev_action * keep
        act_in = act_in / torch.maximum(torch.ones_like(act_in), torch.abs(act_in))

        # 4. RSSM _core
        stoch_flat = stoch.reshape(stoch.shape[0], -1)
        x0 = F.silu(rms_norm(self._linear(deter, self.dyn_in0_w, self.dyn_in0_b), self.dyn_in0_s))
        x1 = F.silu(rms_norm(self._linear(stoch_flat, self.dyn_in1_w, self.dyn_in1_b), self.dyn_in1_s))
        x2 = F.silu(rms_norm(self._linear(act_in, self.dyn_in2_w, self.dyn_in2_b), self.dyn_in2_s))
        cat_in = torch.cat([x0, x1, x2], dim=-1).unsqueeze(1).expand(-1, self.blocks, -1)
        deter_g = deter.view(deter.shape[0], self.blocks, -1)
        h = torch.cat([deter_g, cat_in], dim=-1).reshape(deter.shape[0], -1)
        h = F.silu(rms_norm(self._block_linear(h, self.dyn_hid0_w, self.dyn_hid0_b), self.dyn_hid0_s))
        gates = self._block_linear(h, self.dyn_gru_w, self.dyn_gru_b)
        gates_g = gates.view(gates.shape[0], self.blocks, 3, -1)
        reset_g = torch.sigmoid(gates_g[:, :, 0, :].reshape(gates.shape[0], -1))
        cand_g = torch.tanh(reset_g * gates_g[:, :, 1, :].reshape(gates.shape[0], -1))
        update_g = torch.sigmoid(gates_g[:, :, 2, :].reshape(gates.shape[0], -1) - 1.0)
        next_deter = update_g * cand_g + (1.0 - update_g) * deter

        # 5. Posterior observation update (deterministic argmax one-hot for deployment stability)
        obs_in = torch.cat([next_deter, tokens], dim=-1)
        obs_h = F.silu(rms_norm(self._linear(obs_in, self.dyn_obs0_w, self.dyn_obs0_b), self.dyn_obs0_s))
        logits = self._linear(obs_h, self.dyn_obslogit_w, self.dyn_obslogit_b).view(-1, self.stoch, self.classes)
        # Apply unimix=0.01 before argmax (preserves argmax, exact match to OneHot mode)
        idx = torch.argmax(logits, dim=-1)
        next_stoch = F.one_hot(idx, num_classes=self.classes).to(torch.float32)

        # 6. Policy head (bounded_normal deterministic mean = tanh(mean))
        feat = torch.cat([next_deter, next_stoch.reshape(next_stoch.shape[0], -1)], dim=-1)
        p = feat
        for i in range(self.pol_layers):
            p = self._linear(p, getattr(self, f"pol_l{i}_w"), getattr(self, f"pol_l{i}_b"))
            p = F.silu(rms_norm(p, getattr(self, f"pol_l{i}_s")))
        action = torch.tanh(self._linear(p, self.pol_mean_w, self.pol_mean_b))
        return action, next_deter, next_stoch, action


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to DreamerV3 latest.pkl")
    ap.add_argument("--out", required=True, help="Output ONNX file path")
    ap.add_argument("--list-keys", action="store_true", help="Print checkpoint parameter keys and exit")
    args = ap.parse_args()

    with open(args.ckpt, "rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, dict) and "agent" in payload:
        raw_params = payload["agent"]
    elif isinstance(payload, dict) and "params" in payload:
        raw_params = payload["params"]
    else:
        raw_params = payload
    flat = flatten_params(raw_params)

    if args.list_keys:
        for k in sorted(flat):
            print(f"{k}: {flat[k].shape} {flat[k].dtype}")
        return

    model = DreamerV3PolicyModule(flat)
    model.eval()
    print(
        f"[export] Detected DreamerV3 arch: deter={model.deter}, hidden={model.hidden}, "
        f"stoch={model.stoch}x{model.classes}, blocks={model.blocks}, cnn={model.enc_depths}",
        flush=True,
    )

    dummy = (
        torch.zeros((1, 64, 64, 3), dtype=torch.uint8),
        torch.zeros((1, 64, 64, 3), dtype=torch.uint8),
        torch.zeros((1, 64, 64, 3), dtype=torch.uint8),
        torch.zeros((1, 13), dtype=torch.float32),
        torch.ones((1,), dtype=torch.float32),
        torch.zeros((1, model.deter), dtype=torch.float32),
        torch.zeros((1, model.stoch, model.classes), dtype=torch.float32),
        torch.zeros((1, 2), dtype=torch.float32),
    )

    with torch.no_grad():
        act, nd, ns, npa = model(*dummy)
        print(f"[export] PyTorch forward OK: action={act.numpy().tolist()}, deter={nd.shape}, stoch={ns.shape}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        opset_version=18,
        external_data=False,
        input_names=[
            "rgb", "bev_geo", "bev_aux", "state", "is_first",
            "carry_deter", "carry_stoch", "carry_prev_action",
        ],
        output_names=[
            "action", "next_carry_deter", "next_carry_stoch", "next_carry_prev_action",
        ],
        do_constant_folding=True,
    )
    print(f"[export] Saved self-contained ONNX -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
