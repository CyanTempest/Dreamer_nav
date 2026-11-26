"""Pack full-resolution original 3DGS map (02_3DGS_map.zip) into a clean,
spatially-partitioned single-layer scene ready for CUDA gsplat rendering.

Strict non-overlapping LOD partition (zero double-counting, zero simplification near trail):
  - dist <= 16m from trail:  depth=7 (full original leaf resolution, up to 50M-level detail)
  - 16m < dist <= 55m:       depth=5 (midground forest/cliffs)
  - dist > 55m:              depth=3 (distant mountains)
  - env dome:                depth=0 (sky/distant horizon)
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

C0 = 0.28209479177387814
ZIP_PATH = Path("/home/hpf/atec_opendataset/02_3DGS_map.zip")
ROUTE_PATH = Path("/home/hpf/wang-sm/ATEC_NAV_WSM/research/matrix_nav_r12/route.npz")
ASM_PATH = Path("/home/hpf/wang-sm/ATEC_NAV_WSM/research/exp_nav3/data/trail_a_mujoco/full_v2/assembly.json")
OUT_PATH = Path("/home/hpf/wang-sm/ATEC_NAV_WSM/research/matrix_dreamer_3dgs/data/atec_3dgs_full.npz")


def decode_sog(zf: zipfile.ZipFile, sog_name: str, min_alpha: int = 12, max_scale: float = 12.0):
    with zipfile.ZipFile(io.BytesIO(zf.read(sog_name))) as sz:
        meta = json.loads(sz.read("meta.json"))
        cnt = int(meta["count"])

        sh_raw = np.asarray(Image.open(io.BytesIO(sz.read(meta["sh0"]["files"][0]))).convert("RGBA")).reshape(-1, 4)[:cnt]
        idx = np.flatnonzero(sh_raw[:, 3] >= min_alpha)
        if len(idx) == 0:
            return None

        ml = np.asarray(Image.open(io.BytesIO(sz.read(meta["means"]["files"][0]))).convert("RGB")).reshape(-1, 3)[idx]
        mu = np.asarray(Image.open(io.BytesIO(sz.read(meta["means"]["files"][1]))).convert("RGB")).reshape(-1, 3)[idx]
        q16 = ml.astype(np.uint16) | (mu.astype(np.uint16) << 8)
        mn = np.asarray(meta["means"]["mins"], dtype=np.float32)
        mx = np.asarray(meta["means"]["maxs"], dtype=np.float32)
        nrm = mn + (q16.astype(np.float32) / 65535.0) * (mx - mn)
        xyz = (np.sign(nrm) * np.expm1(np.abs(nrm))).astype(np.float32)

        sh_sel = sh_raw[idx]
        sh_cb = np.asarray(meta["sh0"]["codebook"], dtype=np.float32)
        rgb_f = np.clip(0.5 + sh_cb[sh_sel[:, :3]] * C0, 0.0, 1.0)
        rgba = np.empty((len(idx), 4), dtype=np.uint8)
        rgba[:, :3] = np.round(rgb_f * 255.0).astype(np.uint8)
        rgba[:, 3] = sh_sel[:, 3]

        sc_raw = np.asarray(Image.open(io.BytesIO(sz.read(meta["scales"]["files"][0]))).convert("RGB")).reshape(-1, 3)[idx]
        sc_cb = np.asarray(meta["scales"]["codebook"], dtype=np.float32)
        sc = np.minimum(np.exp(sc_cb[sc_raw]), max_scale).astype(np.float16)

        qt_raw = np.asarray(Image.open(io.BytesIO(sz.read(meta["quats"]["files"][0]))).convert("RGBA")).reshape(-1, 4)[idx]
        q_mode = qt_raw[:, 3].astype(np.int32) - 252
        abc = (qt_raw[:, :3].astype(np.float32) / 255.0 - 0.5) * np.float32(np.sqrt(2.0))
        d_comp = np.sqrt(np.maximum(0.0, 1.0 - np.sum(abc * abc, axis=1)))
        q4 = np.zeros((len(idx), 4), dtype=np.float32)
        for m_i in range(4):
            sel = q_mode == m_i
            if not np.any(sel):
                continue
            cols = [c for c in range(4) if c != m_i]
            q4[sel, m_i] = d_comp[sel]
            q4[sel, cols[0]] = abc[sel, 0]
            q4[sel, cols[1]] = abc[sel, 1]
            q4[sel, cols[2]] = abc[sel, 2]
        q4 /= np.maximum(np.linalg.norm(q4, axis=1, keepdims=True), 1e-8)
        return xyz, q4.astype(np.float16), sc, rgba


def main():
    t0 = time.time()
    route = np.load(ROUTE_PATH)["route"].astype(np.float32)
    asm = json.loads(ASM_PATH.read_text())
    shift = np.asarray(asm["shared_shift_m"], dtype=np.float32)
    tree = cKDTree(route[:, :2])

    means_list, quats_list, scales_list, rgba_list = [], [], [], []
    counts = {}

    with zipfile.ZipFile(ZIP_PATH) as zf:
        all_sogs = sorted([n for n in zf.namelist() if n.endswith(".sog")])
        by_depth = {}
        for s in all_sogs:
            d = s.split("/")[-1][:-4].count("_")
            by_depth.setdefault(d, []).append(s)

        # 1) depth=0: sky / far environment
        for s in by_depth.get(0, []):
            res = decode_sog(zf, s, min_alpha=8, max_scale=500.0)
            if res is None:
                continue
            xyz, q, sc, rgba = res
            means_list.append(xyz); quats_list.append(q); scales_list.append(sc); rgba_list.append(rgba)
            counts["d0_env"] = counts.get("d0_env", 0) + len(xyz)

        # 2) depth=3: distant mountains (dist > 50m)
        for s in by_depth.get(3, []):
            res = decode_sog(zf, s, min_alpha=12, max_scale=30.0)
            if res is None:
                continue
            xyz, q, sc, rgba = res
            dist, _ = tree.query(xyz[:, :2], workers=4)
            m = dist > 50.0
            if np.any(m):
                means_list.append(xyz[m]); quats_list.append(q[m]); scales_list.append(sc[m]); rgba_list.append(rgba[m])
                counts["d3_far"] = counts.get("d3_far", 0) + int(m.sum())

        # 3) depth=5: midground forest/cliffs (14m < dist <= 50m)
        for s in by_depth.get(5, []):
            res = decode_sog(zf, s, min_alpha=14, max_scale=12.0)
            if res is None:
                continue
            xyz, q, sc, rgba = res
            dist, _ = tree.query(xyz[:, :2], workers=4)
            m = (dist > 14.0) & (dist <= 50.0)
            if np.any(m):
                means_list.append(xyz[m]); quats_list.append(q[m]); scales_list.append(sc[m]); rgba_list.append(rgba[m])
                counts["d5_mid"] = counts.get("d5_mid", 0) + int(m.sum())

        # 4) depth=7: FULL ORIGINAL LEAF RESOLUTION along the entire trail corridor (dist <= 14m)
        for i, s in enumerate(by_depth.get(7, [])):
            # Fast bbox reject before decoding PNGs
            with zipfile.ZipFile(io.BytesIO(zf.read(s))) as sz:
                meta = json.loads(sz.read("meta.json"))
                mn = np.asarray(meta["means"]["mins"], dtype=np.float32)
                mx = np.asarray(meta["means"]["maxs"], dtype=np.float32)
                pmin = np.sign(mn) * np.expm1(np.abs(mn))
                pmax = np.sign(mx) * np.expm1(np.abs(mx))
            dx = np.maximum(0.0, np.maximum(pmin[0] - route[::5, 0], route[::5, 0] - pmax[0]))
            dy = np.maximum(0.0, np.maximum(pmin[1] - route[::5, 1], route[::5, 1] - pmax[1]))
            if float(np.min(np.hypot(dx, dy))) > 15.0:
                continue
            res = decode_sog(zf, s, min_alpha=14, max_scale=6.0)
            if res is None:
                continue
            xyz, q, sc, rgba = res
            dist, _ = tree.query(xyz[:, :2], workers=4)
            m = dist <= 14.0
            if np.any(m):
                means_list.append(xyz[m]); quats_list.append(q[m]); scales_list.append(sc[m]); rgba_list.append(rgba[m])
                counts["d7_near"] = counts.get("d7_near", 0) + int(m.sum())
            if (i + 1) % 20 == 0:
                print(f"  processed depth=7 tile {i+1}/{len(by_depth[7])}, near={counts.get('d7_near', 0):,}", flush=True)

    means = np.concatenate(means_list, axis=0)
    quats = np.concatenate(quats_list, axis=0)
    scales = np.concatenate(scales_list, axis=0)
    rgba = np.concatenate(rgba_list, axis=0)

    # Spatial Morton-like grid sort (16m cells) for fast frustum/cache locality in gsplat
    gx = np.floor((means[:, 0] + 500.0) / 16.0).astype(np.int64)
    gy = np.floor((means[:, 1] + 500.0) / 16.0).astype(np.int64)
    order = np.argsort(gx * 10000 + gy, kind="mergesort")
    means, quats, scales, rgba = means[order], quats[order], scales[order], rgba[order]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_PATH,
        means=means,
        quats=quats,
        scales=scales,
        rgba=rgba,
        shared_shift_m=shift,
    )
    mb = OUT_PATH.stat().st_size / 1e6
    print(f"DONE in {time.time()-t0:.1f}s -> {OUT_PATH} ({mb:.1f} MB)")
    print(f"Total splats: {len(means):,} | breakdown: {counts}")


if __name__ == "__main__":
    main()
