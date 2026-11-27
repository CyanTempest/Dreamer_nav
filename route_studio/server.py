"""Local HTTP server for Mac ATEC v9 3DGS Route Studio."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import subprocess
import traceback
from urllib.parse import urlparse

import numpy as np

from compiler import StudioGrid, detect_fork_conflicts, rdp_indices, write_map_pack

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / 'data'
GS_DIR = DATA_DIR / '3dgs'
VENDOR_DIR = HERE / 'vendor'
WORKSPACE_PATH = DATA_DIR / 'workspace.json'
PACK_DIR = DATA_DIR / 'compiled_pack'


def build_terrain_mesh_binary(grid: StudioGrid, mesh_step: int = 3) -> bytes:
    """Build compact binary trail ground mesh + heightfield for 3DGS raycasting & physics overlay."""
    g_sub = grid.ground[::mesh_step, ::mesh_step].astype(np.float32)
    k_sub = grid.known[::mesh_step, ::mesh_step]
    sup_sub = grid.support_sdf[::mesh_step, ::mesh_step]
    obs_sub = grid.obstacle_sdf[::mesh_step, ::mesh_step]
    hnx, hny = g_sub.shape
    h_res = float(grid.res * mesh_step)

    # Valid quad cells: all 4 corners known and local step < 1.35m (avoids vertical cliff stretch artifacts)
    k00 = k_sub[:-1, :-1]
    k10 = k_sub[1:, :-1]
    k01 = k_sub[:-1, 1:]
    k11 = k_sub[1:, 1:]
    z00 = g_sub[:-1, :-1]
    z10 = g_sub[1:, :-1]
    z01 = g_sub[:-1, 1:]
    z11 = g_sub[1:, 1:]
    z_max = np.maximum(np.maximum(z00, z10), np.maximum(z01, z11))
    z_min = np.minimum(np.minimum(z00, z10), np.minimum(z01, z11))
    valid_cell = k00 & k10 & k01 & k11 & np.isfinite(z_max) & ((z_max - z_min) <= 1.35)

    used_v = np.zeros((hnx, hny), dtype=bool)
    used_v[:-1, :-1] |= valid_cell
    used_v[1:, :-1] |= valid_cell
    used_v[:-1, 1:] |= valid_cell
    used_v[1:, 1:] |= valid_cell

    vi, vj = np.nonzero(used_v)
    num_verts = int(len(vi))
    vid_grid = np.full((hnx, hny), -1, dtype=np.int32)
    vid_grid[vi, vj] = np.arange(num_verts, dtype=np.int32)

    vx = grid.origin[0] + vi.astype(np.float32) * h_res
    vy = grid.origin[1] + vj.astype(np.float32) * h_res
    vz = g_sub[vi, vj]
    positions = np.column_stack([vx, vy, vz]).astype(np.float32)

    # Vertex RGBA8 colors encoding physical traversability
    v_sup = sup_sub[vi, vj]
    v_obs = obs_sub[vi, vj]
    colors = np.zeros((num_verts, 4), dtype=np.uint8)
    is_obs = v_obs < 0.0
    is_steep = (~is_obs) & (v_sup > grid.SUPPORT_LIMIT)
    is_tight = (~is_obs) & (~is_steep) & (v_obs < 0.30)
    is_safe = (~is_obs) & (~is_steep) & (v_obs >= 0.30)

    colors[is_obs] = [248, 82, 82, 220]     # Hard obstacle: coral red
    colors[is_steep] = [251, 191, 36, 195]  # Unsupported / high step: amber
    colors[is_tight] = [56, 189, 248, 170]  # Walkable but near edge (<0.30m): cyan
    colors[is_safe] = [52, 211, 153, 155]   # Safe M1 walkable ground: emerald

    ci, cj = np.nonzero(valid_cell)
    v00 = vid_grid[ci, cj].astype(np.uint32)
    v10 = vid_grid[ci + 1, cj].astype(np.uint32)
    v01 = vid_grid[ci, cj + 1].astype(np.uint32)
    v11 = vid_grid[ci + 1, cj + 1].astype(np.uint32)
    tris1 = np.column_stack([v00, v10, v11])
    tris2 = np.column_stack([v00, v11, v01])
    indices = np.empty((len(ci) * 2, 3), dtype=np.uint32)
    indices[0::2] = tris1
    indices[1::2] = tris2
    num_tris = int(len(indices))

    heightmap = np.where(k_sub, g_sub, np.float32(np.nan)).astype(np.float32)

    header_u32 = struct.pack('<8I', 0x33444753, num_verts, num_tris, hnx, hny, 0, 0, 0)
    header_f32 = struct.pack('<4f', float(grid.origin[0]), float(grid.origin[1]), h_res, 0.0)
    return b''.join([
        header_u32,
        header_f32,
        positions.tobytes(),
        colors.tobytes(),
        indices.tobytes(),
        heightmap.tobytes(),
    ])


class StudioState:
    def __init__(self):
        self.grid = StudioGrid(DATA_DIR / 'studio_grid.npz')
        self.terrain_mesh_bytes = build_terrain_mesh_binary(self.grid, mesh_step=3)
        self.presets = json.loads((DATA_DIR / 'presets.json').read_text())
        if WORKSPACE_PATH.is_file():
            saved = json.loads(WORKSPACE_PATH.read_text())
            self.routes = saved.get('routes', self.presets['routes'])
        else:
            self.routes = json.loads(json.dumps(self.presets['routes']))
        self.compiled_cache: dict[str, dict] = {}
        self._recompile_all()

    def _ctrl_z(self, ctrl_pts: list[list[float]]) -> list[float]:
        if not ctrl_pts:
            return []
        arr = np.asarray(ctrl_pts, dtype=np.float64)
        ri = np.clip(
            np.floor((arr - self.grid.origin) / self.grid.res + 0.5).astype(np.int32),
            0,
            [self.grid.nx - 1, self.grid.ny - 1],
        )
        z = self.grid.ground[ri[:, 0], ri[:, 1]]
        return np.round(z.astype(np.float64), 3).tolist()

    def _serialize_compiled(self, comp: dict) -> dict:
        return {
            'id': comp['id'],
            'name': comp['name'],
            'label': comp['label'],
            'color': comp['color'],
            'enabled': comp['enabled'],
            'weight': comp['weight'],
            'control_points': comp['control_points'],
            'control_points_z': self._ctrl_z(comp['control_points']),
            'xy': comp['xy'].tolist(),
            'xyz': np.round(comp['route'], 3).tolist(),
            's': np.round(comp['s'], 2).tolist(),
            'yaw': np.round(comp['yaw'], 3).tolist(),
            'width': np.round(comp['width'], 2).tolist(),
            'gates': np.round(comp['gates'], 2).tolist(),
            'centre_ok': comp['centre_ok'].tolist(),
            'stats': comp['stats'],
        }

    def _recompile_all(self):
        self.compiled_cache.clear()
        for r in self.routes:
            self.compiled_cache[r['id']] = self.grid.compile_route(r, exact_width=False)

    def save_workspace(self):
        WORKSPACE_PATH.write_text(json.dumps({'routes': self.routes}, ensure_ascii=False, indent=2) + '\n')

    def payload(self, include_reference: bool = False) -> dict:
        compiled_list = [self.compiled_cache[r['id']] for r in self.routes]
        conflicts = detect_fork_conflicts(compiled_list)
        out = {
            'map_meta': self.presets['map_meta'],
            'has_3dgs': (GS_DIR / 'manifest_3dgs.json').is_file(),
            'routes': [self._serialize_compiled(c) for c in compiled_list],
            'conflicts': conflicts,
        }
        if include_reference:
            ref = dict(self.presets.get('reference_v9', {}))
            ref['xyz'] = np.round(self.grid.orig_route[::2], 3).tolist()
            out['reference_v9'] = ref
        return out

    def update_routes(self, routes: list[dict], changed_id: str | None = None) -> dict:
        self.routes = routes
        alive = {r['id'] for r in routes}
        for k in list(self.compiled_cache):
            if k not in alive:
                del self.compiled_cache[k]
        for r in routes:
            if changed_id is None or r['id'] == changed_id or r['id'] not in self.compiled_cache:
                self.compiled_cache[r['id']] = self.grid.compile_route(r, exact_width=False)
            else:
                c = self.compiled_cache[r['id']]
                c['name'] = r['name']
                c['label'] = r.get('label', r['name'])
                c['color'] = r.get('color', c['color'])
                c['enabled'] = bool(r.get('enabled', True))
                c['weight'] = float(r.get('weight', 1.0))
        self.save_workspace()
        return self.payload(include_reference=False)

    def auto_center(self, route_id: str) -> dict:
        for r in self.routes:
            if r['id'] == route_id:
                new_ctrl = self.grid.auto_center_points(np.asarray(r['control_points'], dtype=np.float64))
                r['control_points'] = new_ctrl.tolist()
                self.compiled_cache[route_id] = self.grid.compile_route(r, exact_width=False)
                break
        self.save_workspace()
        return self.payload(include_reference=False)

    def slice_route(self, route_id: str, start_m: float, end_m: float, new_name: str, color: str) -> dict:
        comp = self.compiled_cache.get(route_id)
        if comp is None:
            raise ValueError(f'Unknown route {route_id}')
        s = comp['s']
        xy = comp['xy']
        lo = max(0.0, min(float(start_m), float(end_m)))
        hi = min(float(s[-1]), max(float(start_m), float(end_m)))
        if hi - lo < 4.0:
            raise ValueError('截取区间长度至少需要 4 米')
        mask = (s >= lo) & (s <= hi)
        sub_xy = xy[mask]
        idx = rdp_indices(sub_xy, tol=0.08, max_span=7.0)
        new_id = f'route_{len(self.routes) + 1}_{int(lo)}_{int(hi)}'
        spec = {
            'id': new_id,
            'name': new_name,
            'label': f'{new_name} ({lo:.0f}-{hi:.0f}m)',
            'color': color,
            'enabled': True,
            'weight': 1.0,
            'control_points': np.round(sub_xy[idx], 3).tolist(),
        }
        self.routes.append(spec)
        self.compiled_cache[new_id] = self.grid.compile_route(spec, exact_width=False)
        self.save_workspace()
        return self.payload(include_reference=False)

    def reset_presets(self) -> dict:
        self.routes = json.loads(json.dumps(self.presets['routes']))
        self._recompile_all()
        self.save_workspace()
        return self.payload(include_reference=False)

    def probe_point(self, x: float, y: float) -> dict:
        pt = np.array([[x, y]], dtype=np.float64)
        z = float(self.grid.sample_nearest(self.grid.ground, pt, np.nan)[0])
        sup = float(self.grid.sample_nearest(self.grid.support_sdf, pt, 20.0)[0])
        obs = float(self.grid.sample_bilinear(self.grid.obstacle_sdf, pt, -1.0)[0])
        ij = np.floor((pt[0] - self.grid.origin) / self.grid.res + 0.5).astype(int)
        in_bounds = 0 <= ij[0] < self.grid.nx and 0 <= ij[1] < self.grid.ny
        kn = bool(self.grid.known[ij[0], ij[1]]) if in_bounds else False
        d2 = np.sum((self.grid.orig_route[:, :2] - pt) ** 2, axis=1)
        k = int(np.argmin(d2))
        ref_s = float(self.grid.orig_s[k]) if np.sqrt(d2[k]) < 8.0 else None
        return {
            'x': round(x, 2),
            'y': round(y, 2),
            'z': round(z, 2) if kn and np.isfinite(z) else None,
            'known': kn,
            'supported': bool(kn and sup <= self.grid.SUPPORT_LIMIT and obs >= 0.0),
            'hard_obstacle': bool(kn and obs < 0.0),
            'obstacle_clearance_m': round(obs, 2) if kn else None,
            'v9_station_m': round(ref_s, 1) if ref_s is not None else None,
        }

    def compile_and_sync(self, sync_server: bool = True) -> dict:
        exact_compiled = [self.grid.compile_route(r, exact_width=True) for r in self.routes]
        for c in exact_compiled:
            self.compiled_cache[c['id']] = c
        conflicts = detect_fork_conflicts(exact_compiled)
        if PACK_DIR.exists():
            for f in (PACK_DIR / 'routes').glob('*.npz'):
                f.unlink()
        manifest = write_map_pack(self.grid, exact_compiled, PACK_DIR)
        synced_to = None
        sync_error = None
        if sync_server:
            try:
                remote_dir = '~/wang-sm/ATEC_NAV_WSM/research/exp_nav3/data/trail_a_v9_custom'
                subprocess.run(
                    [
                        'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'hpf@100.108.114.64',
                        f'mkdir -p {remote_dir}/routes && rm -f {remote_dir}/routes/*.npz && '
                        f'ln -sfn ../trail_a_v9_frozen/forward {remote_dir}/forward',
                    ],
                    check=True,
                    timeout=20,
                )
                subprocess.run(
                    ['scp', '-q', str(PACK_DIR / 'manifest.json'), f'hpf@100.108.114.64:{remote_dir}/manifest.json'],
                    check=True,
                    timeout=20,
                )
                npz_files = [str(p) for p in (PACK_DIR / 'routes').glob('*.npz')]
                if npz_files:
                    subprocess.run(
                        ['scp', '-q', *npz_files, f'hpf@100.108.114.64:{remote_dir}/routes/'],
                        check=True,
                        timeout=30,
                    )
                synced_to = 'hpf@100.108.114.64:~/wang-sm/ATEC_NAV_WSM/research/exp_nav3/data/trail_a_v9_custom'
            except Exception as exc:
                sync_error = str(exc)
        return {
            'ok': True,
            'pack_dir': str(PACK_DIR),
            'synced_to': synced_to,
            'sync_error': sync_error,
            'manifest': manifest,
            'conflicts': conflicts,
            'state': self.payload(include_reference=False),
        }


STATE: StudioState | None = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        return

    def _safe_write(self, body: bytes):
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_bytes(self, body: bytes, content_type: str, cache: str = 'no-store'):
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', cache)
        self.send_header('Connection', 'close')
        self.end_headers()
        self._safe_write(body)

    def _send_json(self, obj: dict, status: int = 200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        self._safe_write(body)

    def _send_file_range(self, f: Path, content_type: str, head_only: bool = False):
        size = f.stat().st_size
        rng = self.headers.get('Range')
        if rng and rng.startswith('bytes='):
            s_part, e_part = rng[6:].split('-', 1)
            start = int(s_part) if s_part else 0
            end = int(e_part) if e_part else size - 1
            start = max(0, min(start, size - 1))
            end = max(start, min(end, size - 1))
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header('Content-Type', content_type)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length', str(length))
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()
            if not head_only:
                with f.open('rb') as fp:
                    fp.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = fp.read(min(1048576, rem))
                        if not chunk:
                            break
                        self._safe_write(chunk)
                        rem -= len(chunk)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', content_type)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(size))
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.end_headers()
        if not head_only:
            with f.open('rb') as fp:
                while True:
                    chunk = fp.read(1048576)
                    if not chunk:
                        break
                    self._safe_write(chunk)

    def do_HEAD(self):
        self._handle_get(head_only=True)

    def do_GET(self):
        self._handle_get(head_only=False)

    def _handle_get(self, head_only: bool = False):
        parsed = urlparse(self.path)
        if parsed.path in ('/', '/index.html'):
            self._send_file_range(HERE / 'index.html', 'text/html; charset=utf-8', head_only=head_only)
            return
        if parsed.path == '/rollout.html':
            self._send_file_range(HERE / 'rollout.html', 'text/html; charset=utf-8', head_only=head_only)
            return
        if parsed.path == '/matrix_m1_stair.html':
            self._send_file_range(HERE / 'matrix_m1_stair.html', 'text/html; charset=utf-8', head_only=head_only)
            return
        if parsed.path == '/splat_worker.js':
            self._send_bytes((HERE / 'splat_worker.js').read_bytes(), 'application/javascript; charset=utf-8')
            return
        if parsed.path.startswith('/vendor/'):
            name = Path(parsed.path).name
            f = VENDOR_DIR / name
            if f.is_file() and f.parent == VENDOR_DIR:
                self._send_bytes(f.read_bytes(), 'application/javascript; charset=utf-8', cache='max-age=86400')
                return
        if parsed.path.startswith('/3dgs/'):
            name = Path(parsed.path).name
            f = GS_DIR / name
            if f.is_file() and f.parent == GS_DIR:
                if name.endswith('.json'):
                    ctype, cache_hdr = 'application/json; charset=utf-8', 'no-store'
                elif name.endswith('.png'):
                    ctype, cache_hdr = 'image/png', 'no-cache'
                else:
                    ctype, cache_hdr = 'application/octet-stream', 'no-cache'
                self._send_bytes(f.read_bytes(), ctype, cache=cache_hdr)
                return
        if parsed.path.startswith('/rollout/') or parsed.path.startswith('/data/rollout/'):
            roll_dir = DATA_DIR / 'rollout'
            name = Path(parsed.path).name
            f = roll_dir / name
            if f.is_file() and f.parent == roll_dir:
                if name.endswith('.mp4'):
                    self._send_file_range(f, 'video/mp4', head_only=head_only)
                    return
                ctype = 'application/json; charset=utf-8' if name.endswith('.json') else 'application/octet-stream'
                self._send_bytes(f.read_bytes(), ctype, cache='no-store')
                return
        if parsed.path == '/terrain_map.png':
            self._send_bytes((DATA_DIR / 'terrain_map.png').read_bytes(), 'image/png', cache='max-age=3600')
            return
        if parsed.path == '/api/terrain_mesh.bin':
            self._send_bytes(STATE.terrain_mesh_bytes, 'application/octet-stream', cache='max-age=3600')
            return
        if parsed.path == '/api/init':
            self._send_json(STATE.payload(include_reference=True))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get('Content-Length', '0'))
        raw = self.rfile.read(length) if length > 0 else b'{}'
        try:
            req = json.loads(raw.decode('utf-8'))
            if parsed.path == '/api/update':
                self._send_json(STATE.update_routes(req['routes'], req.get('changed_id')))
            elif parsed.path == '/api/auto_center':
                self._send_json(STATE.auto_center(req['route_id']))
            elif parsed.path == '/api/slice':
                self._send_json(
                    STATE.slice_route(
                        req['route_id'], float(req['start_m']), float(req['end_m']), req['name'], req['color']
                    )
                )
            elif parsed.path == '/api/reset_presets':
                self._send_json(STATE.reset_presets())
            elif parsed.path == '/api/probe':
                self._send_json(STATE.probe_point(float(req['x']), float(req['y'])))
            elif parsed.path == '/api/export':
                self._send_json(STATE.compile_and_sync(bool(req.get('sync_server', True))))
            else:
                self._send_json({'error': f'Unknown endpoint {parsed.path}'}, status=404)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({'error': str(exc)}, status=400)


def main():
    global STATE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()
    STATE = StudioState()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'ATEC v9 3DGS Route Studio listening on http://{args.host}:{args.port}', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
