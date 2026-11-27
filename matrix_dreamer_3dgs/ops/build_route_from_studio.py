"""Build v6 MATRiX+3DGS route data from the Route Studio forward_smooth route edited by the user.

Outputs (data_v6/): route.npz, ground.npy, window_00..13.json, stairs_standing.json, station_map.json, route_report.md.
Gates keep the PHYSICAL positions of the old gates (the last one is the official 721.83m finish gate).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDIO = ROOT.parent / "route_studio"
sys.path.insert(0, str(STUDIO))
sys.path.insert(0, str(ROOT / "src"))

from compiler import StudioGrid  # noqa: E402
from reward_referee import TrailReferee  # noqa: E402

SHIFT = np.array([-5.75609605, -15.03482884, -0.62920463], dtype=np.float64)
LATS = np.linspace(-1.5, 1.5, 17)
OLD_KEYS = [0.75, 5.3, 9.6, 24.0, 150.0, 180.0, 247.0, 300.0, 394.0, 500.0, 528.0, 539.0, 548.0,
            640.0, 650.0, 676.0, 683.0, 693.0, 695.0, 707.0, 711.0, 716.0, 721.83]


def project(route_xy: np.ndarray, s: np.ndarray, p: np.ndarray, hint: float, back: float = 6.0, ahead: float = 8.0):
    """Same local segment projection as TrailReferee.locate (world frame)."""
    lo = max(0, int(np.searchsorted(s, hint - back)))
    hi = min(len(s) - 1, int(np.searchsorted(s, hint + ahead)))
    seg = route_xy[lo:hi + 1]
    dif = np.diff(seg, axis=0)
    t = np.clip(((p - seg[:-1]) * dif).sum(1) / np.maximum((dif * dif).sum(1), 1e-12), 0.0, 1.0)
    delta = p - (seg[:-1] + t[:, None] * dif)
    i = int(np.argmin((delta * delta).sum(1)))
    s_val = float(s[lo + i] + t[i] * (s[lo + i + 1] - s[lo + i]))
    unit = dif[i] / max(float(np.linalg.norm(dif[i])), 1e-12)
    lat = float(delta[i] @ np.array([-unit[1], unit[0]]))
    return s_val, lat, float(np.sqrt((delta[i] ** 2).sum()))


def interp_xy(route_xy, s, q):
    return np.array([np.interp(q, s, route_xy[:, 0]), np.interp(q, s, route_xy[:, 1])])


def zone_stats(xy, s, width, a, b):
    m = (s >= a) & (s < b)
    tan = np.diff(xy, axis=0)
    hd = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
    sm = 0.5 * (s[1:] + s[:-1])
    net = []
    for s0 in np.arange(a, max(a + 0.1, b - 3.0), 1.0):
        k = (sm >= s0) & (sm < s0 + 3.0)
        if k.sum() >= 3:
            net.append(abs(math.degrees(hd[k][-1] - hd[k][0])))
    return (float(np.median(net)) if net else float("nan")), float(np.median(width[m])) if m.any() else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, default=STUDIO / "data" / "workspace.json")
    ap.add_argument("--route-id", default="forward_smooth")
    ap.add_argument("--old-route", type=Path, required=True)
    ap.add_argument("--old-ground", type=Path, required=True)
    ap.add_argument("--old-data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "data_v6")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    grid = StudioGrid(STUDIO / "data" / "studio_grid.npz")
    spec = next(r for r in json.loads(args.workspace.read_text())["routes"] if r["id"] == args.route_id)
    comp = grid.compile_route(spec, exact_width=True)
    old = np.load(args.old_route)
    o_xy = old["route"][:, :2].astype(np.float64)
    o_s = old["s"].astype(np.float64)
    o_w = old["width"].astype(np.float64)

    xy = np.asarray(comp["xy"], dtype=np.float64)
    s = comp["s"].astype(np.float64)
    width = np.asarray(comp["width"], dtype=np.float64)
    z = grid.sample_bilinear(grid.ground, xy, np.nan)
    bad = np.isnan(z)
    if bad.any():
        z[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), z[~bad])

    # old -> new station map through physical positions (sequential hint keeps switchbacks unambiguous)
    def old_to_new(qs):
        out, hint = [], 0.0
        for q in qs:
            p = interp_xy(o_xy, o_s, q)
            # coarse global search on first call / after jumps, then local
            d = np.linalg.norm(xy - p, axis=1)
            cand = np.flatnonzero(d < max(3.0, d.min() + 1.0))
            near = cand[np.argmin(np.abs(s[cand] - hint))] if hint > 0 else int(np.argmin(d))
            sv, lat, dist = project(xy, s, p, float(s[near]))
            out.append((sv, lat, dist))
            hint = sv
        return out

    gates_new = [r[0] for r in old_to_new(old["gates"].astype(np.float64))]
    gates_new = np.asarray(gates_new, dtype=np.float32)
    assert np.all(np.diff(gates_new) > 0), gates_new
    assert s[-1] >= gates_new[-1], (s[-1], gates_new[-1])

    # Keep the training corridor width: the studio's exact M1-footprint width is far stricter (old route
    # re-measured that way: median 1.05m, 46% at the 1.0m floor vs stored median 1.53m), which would silently
    # make the width-aware v6 lateral penalty much harsher. Carry the old width over by physical position.
    exact_width = width
    old_grid = np.arange(0.0, float(o_s[-1]), 0.5)
    new_of_old = np.maximum.accumulate(np.array([r[0] for r in old_to_new(old_grid)]))
    width = np.interp(np.interp(s, new_of_old, old_grid), o_s, o_w)

    np.savez(args.out / "route.npz",
             route=np.column_stack([xy, z]).astype(old["route"].dtype),
             s=s.astype(old["s"].dtype), width=width.astype(old["width"].dtype), gates=gates_new.astype(old["gates"].dtype))

    # ground cross-sections along the new route ([s, lat, z_world]), normal = (-tan_y, tan_x)
    tan = np.gradient(xy, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    pts = xy[:, None, :] + LATS[None, :, None] * nrm[:, None, :]
    gz = grid.sample_bilinear(grid.ground, pts.reshape(-1, 2), np.nan).reshape(len(s), len(LATS))
    ground = np.stack([np.repeat(s[:, None], len(LATS), 1), np.repeat(LATS[None], len(s), 0), gz], -1)
    np.save(args.out / "ground.npy", ground.astype(np.load(args.old_ground).dtype))

    # spawn pose banks: verify frame on the OLD route first, then re-station on the NEW route
    old_ref = TrailReferee(str(args.old_route), str(args.old_ground), SHIFT)
    rep_frame, nmoved = [], 0
    for fp in sorted(args.old_data.glob("window_*.json")) + [args.old_data / "stairs_standing.json"]:
        raw = json.loads(fp.read_text())
        entries = raw if isinstance(raw, list) else list(raw.values())
        errs = []
        for e in entries:
            if "station_m" not in e or "qpos" not in e:
                continue
            pm = np.asarray(e["qpos"][:3], dtype=np.float64)
            s_old, *_ = old_ref.locate(np.r_[pm, 0, 0, 0, 1], float(e["station_m"]))
            errs.append(abs(s_old - float(e["station_m"])))
            p_world = pm[:2] + SHIFT[:2]
            sv, lat, dist = project_hint(xy, s, p_world, float(e["station_m"]), o_xy, o_s)
            e["station_m"] = sv
            if "lateral_m" in e:
                e["lateral_m"] = lat
            nmoved += 1
        if errs:
            rep_frame.append((fp.name, float(np.median(errs)), float(np.max(errs)), len(errs)))
        (args.out / fp.name).write_text(json.dumps(raw))
    for name, med, mx, n in rep_frame:
        assert med < 0.1, (name, med)

    km = old_to_new(OLD_KEYS)
    smap = {"old_to_new": {f"{q:g}": round(r[0], 2) for q, r in zip(OLD_KEYS, km)},
            "dist_old_point_to_new_line_m": {f"{q:g}": round(r[2], 2) for q, r in zip(OLD_KEYS, km)},
            "new_length_m": round(float(s[-1]), 2), "new_finish_gate_m": round(float(gates_new[-1]), 2),
            "old_finish_gate_m": round(float(old["gates"][-1]), 2)}
    (args.out / "station_map.json").write_text(json.dumps(smap, indent=1))

    # report
    d_new_to_old = np.array([np.min(np.linalg.norm(o_xy - p, axis=1)) for p in xy[::5]])
    lines = ["# v6 route report", "",
             f"- new length {s[-1]:.2f} m (old {o_s[-1]:.2f} m), finish gate new {gates_new[-1]:.2f} m (old {float(old['gates'][-1]):.2f} m)",
             f"- new->old line distance: median {np.median(d_new_to_old):.3f} m, p90 {np.percentile(d_new_to_old, 90):.3f} m, max {d_new_to_old.max():.3f} m",
             f"- compile stats: {json.dumps(comp['stats'], ensure_ascii=False)}",
             f"- pose frame check (old route, |recomputed - stored| station): " + "; ".join(f"{n} med {a:.3f} max {b:.3f} (n={c})" for n, a, b, c in rep_frame),
             f"- ground nan fraction {np.isnan(gz).mean():.4f}; |z(lat=0) - route z| p99 {np.nanpercentile(np.abs(gz[:, 8] - z), 99):.4f} m",
             f"- width carried from old route: median {np.median(width):.2f} m (studio exact-footprint width median {np.median(exact_width):.2f} m, not used)",
             "", "| zone (old m) | turn/3m old | turn/3m new | width old | width new |", "|---|---|---|---|---|"]
    for a, b in [(100, 500), (0, 10), (186, 215), (528, 548), (668, 680), (686, 697), (698, 721.83)]:
        na, nb = old_to_new([a])[0][0], old_to_new([b])[0][0]
        to, wo = zone_stats(o_xy, o_s, o_w, a, b)
        tn, wn = zone_stats(xy, s, width, na, nb)
        lines.append(f"| {a}-{b} | {to:.1f} deg | {tn:.1f} deg | {wo:.2f} | {wn:.2f} |")
    (args.out / "route_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(smap, indent=1))


def project_hint(xy, s, p, old_station, o_xy, o_s):
    """Project world point p onto (xy, s) using the old station as a physical hint (robust at switchbacks)."""
    ph = interp_xy(o_xy, o_s, old_station)
    d = np.linalg.norm(xy - ph, axis=1)
    hint = float(s[int(np.argmin(d))])
    return project(xy, s, p, hint, back=10.0, ahead=10.0)


if __name__ == "__main__":
    main()
