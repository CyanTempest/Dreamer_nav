"""Pure-NumPy route compiler, M1 footprint validator, corridor width estimator, and fork-conflict detector."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def turning_radius(xy: np.ndarray) -> np.ndarray:
    if len(xy) < 3:
        return np.full(len(xy), np.inf, dtype=np.float64)
    a, b, c = xy[:-2], xy[1:-1], xy[2:]
    ab = np.linalg.norm(b - a, axis=1)
    bc = np.linalg.norm(c - b, axis=1)
    ca = np.linalg.norm(c - a, axis=1)
    u, v = b - a, c - a
    cross = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    with np.errstate(invalid='ignore', divide='ignore'):
        r = ab * bc * ca / np.maximum(2.0 * cross, 1e-12)
    return np.r_[np.inf, r, np.inf]


def rdp_indices(pts: np.ndarray, tol: float = 0.10, max_span: float = 9.0) -> np.ndarray:
    n = len(pts)
    if n <= 2:
        return np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i <= 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        norm = float(np.linalg.norm(ab))
        p = pts[i + 1:j] - a
        d = np.linalg.norm(p, axis=1) if norm < 1e-8 else np.abs(ab[0] * p[:, 1] - ab[1] * p[:, 0]) / norm
        k_rel = int(np.argmax(d))
        if float(d[k_rel]) > tol:
            k = i + 1 + k_rel
            keep[k] = True
            stack.append((i, k))
            stack.append((k, j))
        elif float(arc[j] - arc[i]) > max_span:
            mid = 0.5 * (arc[i] + arc[j])
            k = int(np.clip(np.searchsorted(arc, mid), i + 1, j - 1))
            keep[k] = True
            stack.append((i, k))
            stack.append((k, j))
    return np.flatnonzero(keep)


def catmull_rom_resample(ctrl: np.ndarray, spacing: float = 0.20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centripetal Catmull-Rom spline through ctrl[P, 2], resampled uniformly every `spacing` metres."""
    pts = np.asarray(ctrl, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError('At least 2 control points are required')
    # Drop consecutive duplicate points
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-3]
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError('Control points must have nonzero total length')
    if len(pts) == 2:
        total = float(np.linalg.norm(pts[1] - pts[0]))
        n = max(1, int(round(total / spacing)))
        s = np.linspace(0.0, total, n + 1)
        u = (s / max(total, 1e-9))[:, None]
        xy = pts[0] * (1.0 - u) + pts[1] * u
        yaw = np.full(len(s), float(np.arctan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])))
        return xy, s, yaw

    # Phantom endpoints via reflection
    p0 = 2.0 * pts[0] - pts[1]
    pn = 2.0 * pts[-1] - pts[-2]
    ext = np.vstack([p0, pts, pn])

    dense = []
    for i in range(len(pts) - 1):
        p_0, p_1, p_2, p_3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        chord = float(np.linalg.norm(p_2 - p_1))
        steps = max(8, int(np.ceil(chord / 0.04)))

        def tj(ti, pa, pb):
            return ti + max(float(np.linalg.norm(pb - pa)) ** 0.5, 1e-4)

        t0 = 0.0
        t1 = tj(t0, p_0, p_1)
        t2 = tj(t1, p_1, p_2)
        t3 = tj(t2, p_2, p_3)
        t = np.linspace(t1, t2, steps, endpoint=(i == len(pts) - 2))[:, None]
        a1 = (t1 - t) / (t1 - t0) * p_0 + (t - t0) / (t1 - t0) * p_1
        a2 = (t2 - t) / (t2 - t1) * p_1 + (t - t1) / (t2 - t1) * p_2
        a3 = (t3 - t) / (t3 - t2) * p_2 + (t - t2) / (t3 - t2) * p_3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        dense.append(c)

    curve = np.vstack(dense)
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(seg)]
    total = float(arc[-1])
    n_st = max(2, int(round(total / spacing)))
    s = np.linspace(0.0, total, n_st + 1)
    xy = np.column_stack([np.interp(s, arc, curve[:, 0]), np.interp(s, arc, curve[:, 1])])
    # Recompute exact chord cumulative arc length on the resampled polyline (TrailBank contract)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
    return xy, s, yaw


def gates_for(length: float) -> np.ndarray:
    end = max(0.5, length - 0.18)
    return np.linspace(end / 8.0, end, 8).astype(np.float32)


class StudioGrid:
    """Exact M1 footprint and corridor width evaluator matching nav4 TrailEnv."""

    ENVELOPE = (1.03, 0.58)
    SUPPORT_LIMIT = 0.025

    def __init__(self, npz_path: Path):
        with np.load(npz_path) as z:
            self.origin = z['origin'].astype(np.float64)
            self.res = float(z['res'])
            self.ground = z['ground'].astype(np.float32)
            self.support_sdf = z['support_sdf'].astype(np.float32)
            self.obstacle_sdf = z['obstacle_sdf'].astype(np.float32)
            shape = tuple(int(v) for v in z['shape'])
            self.nx, self.ny = shape
            self.known = np.unpackbits(z['known'], axis=1)[:, :self.ny].astype(bool)
            self.orig_route = z['orig_route'].astype(np.float32)
            self.orig_s = z['orig_s'].astype(np.float32)
            self.orig_yaw = z['orig_yaw'].astype(np.float32)
            self.orig_width = z['orig_width'].astype(np.float32)
            self.orig_gates = z['orig_gates'].astype(np.float32)

        self.foot_exact = self._make_foot((43, 25))
        self.foot_fast = self._make_foot((13, 9))

    def _make_foot(self, counts: tuple[int, int]) -> np.ndarray:
        lx = np.linspace(-self.ENVELOPE[0] / 2.0, self.ENVELOPE[0] / 2.0, counts[0])
        ly = np.linspace(-self.ENVELOPE[1] / 2.0, self.ENVELOPE[1] / 2.0, counts[1])
        return np.stack(np.meshgrid(lx, ly, indexing='ij'), axis=-1).reshape(-1, 2).astype(np.float64)

    def sample_nearest(self, arr: np.ndarray, xy: np.ndarray, fill: float) -> np.ndarray:
        p = (xy - self.origin) / self.res
        ij = np.floor(p + 0.5).astype(np.int32)
        valid = (ij[..., 0] >= 0) & (ij[..., 1] >= 0) & (ij[..., 0] < self.nx) & (ij[..., 1] < self.ny)
        ci = np.clip(ij[..., 0], 0, self.nx - 1)
        cj = np.clip(ij[..., 1], 0, self.ny - 1)
        out = arr[ci, cj].astype(np.float32)
        return np.where(valid, out, np.float32(fill))

    def sample_bilinear(self, arr: np.ndarray, xy: np.ndarray, fill: float) -> np.ndarray:
        p = (xy - self.origin) / self.res
        ij = np.floor(p).astype(np.int32)
        u = (p - ij).astype(np.float32)

        def gather(di: int, dj: int) -> np.ndarray:
            ii = ij[..., 0] + di
            jj = ij[..., 1] + dj
            valid = (ii >= 0) & (jj >= 0) & (ii < self.nx) & (jj < self.ny)
            val = arr[np.clip(ii, 0, self.nx - 1), np.clip(jj, 0, self.ny - 1)].astype(np.float32)
            return np.where(valid, val, np.float32(fill))

        a, b, c, d = gather(0, 0), gather(1, 0), gather(0, 1), gather(1, 1)
        return (a * (1.0 - u[..., 0]) + b * u[..., 0]) * (1.0 - u[..., 1]) + (
            c * (1.0 - u[..., 0]) + d * u[..., 0]
        ) * u[..., 1]

    def poses_feasible(self, xy: np.ndarray, yaw: np.ndarray, exact: bool = True) -> np.ndarray:
        foot = self.foot_exact if exact else self.foot_fast
        n = len(xy)
        ok = np.empty(n, dtype=bool)
        c, s = np.cos(yaw), np.sin(yaw)
        for a in range(0, n, 512):
            b = min(n, a + 512)
            ca, sa = c[a:b, None], s[a:b, None]
            fx, fy = foot[None, :, 0], foot[None, :, 1]
            wx = xy[a:b, 0:1] + ca * fx - sa * fy
            wy = xy[a:b, 1:2] + sa * fx + ca * fy
            pts = np.stack([wx, wy], axis=-1)
            sup = self.sample_nearest(self.support_sdf, pts, 20.0)
            obs = self.sample_bilinear(self.obstacle_sdf, pts, -1.0)
            ok[a:b] = np.all((sup <= self.SUPPORT_LIMIT) & (obs >= 0.0), axis=1)
        return ok

    def lateral_tube(
        self, xy: np.ndarray, yaw: np.ndarray, max_offset: float = 1.5, step: float = 0.05, exact: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (left_bound[K], right_bound[K], width_clipped[K]) around offset=0."""
        offsets = np.arange(-max_offset, max_offset + 1e-9, step)
        m = len(offsets)
        zero = int(np.argmin(np.abs(offsets)))
        n = len(xy)
        nrm = np.column_stack([-np.sin(yaw), np.cos(yaw)])
        all_xy = (xy[:, None, :] + nrm[:, None, :] * offsets[None, :, None]).reshape(-1, 2)
        all_yaw = np.repeat(yaw, m)
        feas = self.poses_feasible(all_xy, all_yaw, exact=exact).reshape(n, m)

        # Contiguous feasible span connected to zero (or nearest feasible offset if zero is blocked)
        left = np.zeros(n, dtype=np.float64)
        right = np.zeros(n, dtype=np.float64)
        for k in range(n):
            row = feas[k]
            if row[zero]:
                li = zero
                while li > 0 and row[li - 1]:
                    li -= 1
                ri = zero
                while ri < m - 1 and row[ri + 1]:
                    ri += 1
                left[k] = offsets[li]
                right[k] = offsets[ri]
            elif row.any():
                # Find nearest feasible offset so auto-centering knows which way to nudge!
                idx = np.flatnonzero(row)
                anchor = int(idx[np.argmin(np.abs(offsets[idx]))])
                li = ri = anchor
                while li > 0 and row[li - 1]:
                    li -= 1
                while ri < m - 1 and row[ri + 1]:
                    ri += 1
                left[k] = offsets[li]
                right[k] = offsets[ri]
            else:
                left[k] = right[k] = 0.0

        # Symmetric safe corridor width around route centreline (matching TrailEnv |lateral| <= width/2)
        sym_half = np.where(feas[:, zero], np.minimum(-left, right) + 0.5 * step, 0.5)
        width = np.clip(2.0 * sym_half, 1.0, 3.0).astype(np.float32)
        return left, right, width

    def auto_center_points(self, ctrl: np.ndarray) -> np.ndarray:
        """Smooth and nudge a control-point route toward the center of the physical walkable corridor."""
        xy, s, yaw = catmull_rom_resample(ctrl, spacing=0.25)
        left, right, _ = self.lateral_tube(xy, yaw, max_offset=1.0, step=0.05, exact=False)
        span = right - left
        margin = np.minimum(0.10, 0.25 * span)
        lo = left + margin
        hi = right - margin
        mid = 0.5 * (lo + hi)

        # Projected curvature-regularized relaxation: min sum (o_i - mid_i)^2 + lam * sum (o_{i-1} - 2 o_i + o_{i+1})^2
        o = mid.copy()
        # Keep start and end gently anchored unless infeasible
        feas0 = self.poses_feasible(xy[[0, -1]], yaw[[0, -1]], exact=True)
        lam = 18.0
        for _ in range(120):
            if len(o) >= 5:
                d4 = o[:-4] - 4.0 * o[1:-3] + 6.0 * o[2:-2] - 4.0 * o[3:-1] + o[4:]
                grad = (o[2:-2] - mid[2:-2]) + lam * d4
                o[2:-2] = np.clip(o[2:-2] - 0.012 * grad, lo[2:-2], hi[2:-2])
            if len(o) >= 3:
                o[1] = np.clip(0.5 * (o[0] + o[2]) * 0.7 + 0.3 * mid[1], lo[1], hi[1])
                o[-2] = np.clip(0.5 * (o[-3] + o[-1]) * 0.7 + 0.3 * mid[-2], lo[-2], hi[-2])
            if feas0[0]:
                o[0] = 0.0
            else:
                o[0] = mid[0]
            if feas0[1]:
                o[-1] = 0.0
            else:
                o[-1] = mid[-1]

        nrm = np.column_stack([-np.sin(yaw), np.cos(yaw)])
        new_xy = xy + nrm * o[:, None]
        idx = rdp_indices(new_xy, tol=0.09, max_span=8.5)
        return np.round(new_xy[idx], 3)

    def compile_route(self, route_spec: dict, exact_width: bool = False) -> dict:
        ctrl = np.asarray(route_spec['control_points'], dtype=np.float64)
        xy, s, yaw = catmull_rom_resample(ctrl, spacing=0.20)
        centre_ok = self.poses_feasible(xy, yaw, exact=True)
        # Auto-trim up to 0.8 m (4 stations) at extreme tips if spline endpoint reflection nudged tip near edge
        if len(xy) > 12 and centre_ok[4:-4].any():
            lo_trim = 0
            while lo_trim < 4 and not centre_ok[lo_trim]:
                lo_trim += 1
            hi_trim = len(xy) - 1
            while hi_trim > len(xy) - 5 and not centre_ok[hi_trim]:
                hi_trim -= 1
            if lo_trim > 0 or hi_trim < len(xy) - 1:
                xy = xy[lo_trim:hi_trim + 1].copy()
                s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
                yaw = np.unwrap(np.arctan2(np.gradient(xy[:, 1]), np.gradient(xy[:, 0])))
                centre_ok = self.poses_feasible(xy, yaw, exact=True)
        left, right, width = self.lateral_tube(xy, yaw, max_offset=1.5, step=0.05, exact=exact_width)

        # Ground z at nearest map cell (same contract as build_trail_map.py)
        ri = np.clip(np.floor((xy - self.origin) / self.res + 0.5).astype(np.int32), 0, [self.nx - 1, self.ny - 1])
        z = self.ground[ri[:, 0], ri[:, 1]]
        route3 = np.column_stack([xy, z]).astype(np.float32)
        rad = turning_radius(xy)
        gates = gates_for(float(s[-1]))
        # Ensure final gate does not exceed last feasible station if trailing tip is near boundary
        if centre_ok.any():
            last_ok_s = float(s[np.flatnonzero(centre_ok)[-1]])
            if gates[-1] > last_ok_s:
                gates = gates_for(last_ok_s + 0.18)
                gates[-1] = min(gates[-1], np.float32(last_ok_s))

        blocked_idx = np.flatnonzero(~centre_ok)
        return {
            'id': route_spec['id'],
            'name': route_spec['name'],
            'label': route_spec.get('label', route_spec['name']),
            'color': route_spec.get('color', '#38bdf8'),
            'enabled': bool(route_spec.get('enabled', True)),
            'weight': float(route_spec.get('weight', 1.0)),
            'control_points': np.round(ctrl, 3).tolist(),
            'xy': np.round(xy, 3),
            'route': route3,
            's': s.astype(np.float32),
            'yaw': yaw.astype(np.float32),
            'width': width,
            'gates': gates,
            'centre_ok': centre_ok,
            'stats': {
                'length_m': round(float(s[-1]), 2),
                'stations': int(len(s)),
                'feasible_pct': round(100.0 * float(centre_ok.mean()), 2),
                'blocked_count': int(len(blocked_idx)),
                'blocked_s_preview': [round(float(s[k]), 1) for k in blocked_idx[:12]],
                'min_turn_radius_m': round(float(np.min(rad)), 2),
                'tight_under_1p5m': int(np.sum(rad < 1.5)),
                'mean_width_m': round(float(width.mean()), 2),
                'start_ok': bool(centre_ok[0]),
                'end_ok': bool(centre_ok[-1]),
            },
        }


def detect_fork_conflicts(compiled_routes: list[dict]) -> list[dict]:
    """Detect same-direction diverging forks among enabled routes (cannot be disambiguated without route input)."""
    active = [r for r in compiled_routes if r['enabled'] and len(r['xy']) >= 20]
    conflicts = []
    lookahead_steps = 20  # 20 * 0.2m = 4.0m ahead
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            ra, rb = active[i], active[j]
            # Subsample every 5 stations (1.0m) for fast pairwise check
            ia = np.arange(0, len(ra['xy']) - lookahead_steps, 5)
            ib = np.arange(0, len(rb['xy']) - lookahead_steps, 5)
            if len(ia) == 0 or len(ib) == 0:
                continue
            pa, pb = ra['xy'][ia], rb['xy'][ib]
            diff = pa[:, None, :] - pb[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1)
            near_a, near_b = np.nonzero(dist2 <= 0.85 ** 2)
            if len(near_a) == 0:
                continue
            dyaw = np.abs(wrap_angle(ra['yaw'][ia[near_a]] - rb['yaw'][ib[near_b]]))
            same_dir = dyaw < np.deg2rad(55.0)
            if not np.any(same_dir):
                continue
            for ka, kb in zip(ia[near_a[same_dir]], ib[near_b[same_dir]]):
                ahead_a = ra['xy'][min(len(ra['xy']) - 1, ka + lookahead_steps)]
                ahead_b = rb['xy'][min(len(rb['xy']) - 1, kb + lookahead_steps)]
                sep = float(np.linalg.norm(ahead_a - ahead_b))
                if sep > 0.95:
                    pt = 0.5 * (ra['xy'][ka] + rb['xy'][kb])
                    # Deduplicate nearby conflict markers within 6m
                    if any(np.linalg.norm(pt - np.array(c['xy'])) < 6.0 for c in conflicts):
                        continue
                    conflicts.append({
                        'xy': [round(float(pt[0]), 2), round(float(pt[1]), 2)],
                        'route_a': ra['name'],
                        's_a': round(float(ra['s'][ka]), 1),
                        'route_b': rb['name'],
                        's_b': round(float(rb['s'][kb]), 1),
                        'separation_4m_ahead': round(sep, 2),
                    })
    return conflicts


def write_map_pack(grid: StudioGrid, compiled_routes: list[dict], pack_dir: Path, terrain_rel: str = 'forward/map.npz') -> dict:
    """Write lightweight multi-route pack directory ready for TrailBank."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    routes_dir = pack_dir / 'routes'
    routes_dir.mkdir(exist_ok=True)

    enabled = [r for r in compiled_routes if r['enabled']]
    if not enabled:
        raise ValueError('At least one route must be enabled to export a training map pack')

    records = [
        {
            'name': 'forward',
            'path': terrain_rel,
            'role': 'official_eval_benchmark',
            'weight': 0.0,
        }
    ]
    used_names = {'forward'}
    train_names = []
    for r in enabled:
        slug = ''.join(ch if (ch.isalnum() or ch in '_-') else '_' for ch in r['name']).strip('_') or 'custom'
        if slug in used_names:
            slug = f'{slug}_custom'
        used_names.add(slug)
        rel_npz = f'routes/{slug}.npz'
        out_npz = pack_dir / rel_npz
        np.savez_compressed(
            out_npz,
            route=r['route'].astype(np.float32),
            s=r['s'].astype(np.float32),
            yaw=r['yaw'].astype(np.float32),
            width=r['width'].astype(np.float32),
            gates=r['gates'].astype(np.float32),
        )
        sha = hashlib.sha256(out_npz.read_bytes()).hexdigest()
        records.append({
            'name': slug,
            'label': r['label'],
            'terrain': terrain_rel,
            'route_path': rel_npz,
            'route_sha256': sha,
            'weight': max(0.01, float(r['weight'])),
            'segment_length_m': float(r['s'][-1]),
            'stations': int(len(r['s'])),
            'stats': r['stats'],
        })
        train_names.append(slug)

    manifest = {
        'schema': 'nav4_multiroute_v1',
        'acceptance_direction': 'forward',
        'train_maps': train_names,
        'eval_maps': ['forward'],
        'maps': records,
    }
    (pack_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest
