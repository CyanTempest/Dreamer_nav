"""Unix-domain socket server for real-time Original 3DGS rendering via CUDA gsplat.

Protocol (binary framing for sub-ms IPC across isolated MATRiX namespaces):
  Request:  [req_type: u8] [width: u16] [height: u16] [fov_x: f32] [pitch_deg: f32] [pose: 7*f32]  (41 bytes)
            req_type=0 -> front camera, req_type=1 -> follow 3rd-person camera, req_type=255 -> shutdown
  Response: [nbytes: u32] [raw uint8 RGB bytes (H*W*3)]
"""
from __future__ import annotations

import argparse
import os
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch

from gs3d_renderer import Original3DGSRenderer

REQ_FMT = "<BHHff7f"
REQ_SIZE = struct.calcsize(REQ_FMT)


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--sock", default="/tmp/m3dgs/gs3d.sock")
    ap.add_argument("--radius", type=float, default=28.0)
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.25, device=0)
    t0 = time.time()
    renderer = Original3DGSRenderer(args.scene, args.index, device="cuda:0", radius_m=args.radius)
    warmup_pose = np.array([-3.0, -10.0, 0.5, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    _ = renderer.render_front(warmup_pose, size=64)
    print(f"[gs3d_server] Ready in {time.time()-t0:.2f}s (42.6M splats indexed, sock={args.sock})", flush=True)

    sock_path = Path(args.sock)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(str(sock_path), 0o666)
    srv.listen(16)

    gpu_lock = threading.Lock()
    stop_flag = threading.Event()
    stats = {"frames": 0, "t_start": time.time()}

    def handle(conn: socket.socket):
        try:
            while not stop_flag.is_set():
                raw = recv_exact(conn, REQ_SIZE)
                if raw is None:
                    break
                vals = struct.unpack(REQ_FMT, raw)
                rtype, w, h, fov, pitch = vals[0], vals[1], vals[2], vals[3], vals[4]
                if rtype == 255:
                    stop_flag.set()
                    conn.sendall(struct.pack("<I", 0))
                    break
                pose = np.asarray(vals[5:12], dtype=np.float32)
                with gpu_lock:
                    if rtype == 0:
                        img = renderer.render_front(pose, size=w, fov_x_deg=fov, pitch_deg=pitch)
                    else:
                        img = renderer.render_follow(pose, width=w, height=h, fov_x_deg=fov)
                payload = np.ascontiguousarray(img, dtype=np.uint8).tobytes()
                conn.sendall(struct.pack("<I", len(payload)) + payload)
                stats["frames"] += 1
                if stats["frames"] % 500 == 0:
                    dt = max(time.time() - stats["t_start"], 1e-3)
                    print(f"[gs3d_server] rendered={stats['frames']} frames ({stats['frames']/dt:.1f} fps)", flush=True)
        except Exception as e:
            print(f"[gs3d_server] client error: {e}", flush=True)
        finally:
            conn.close()

    srv.settimeout(1.0)
    while not stop_flag.is_set():
        try:
            conn, _ = srv.accept()
            threading.Thread(target=handle, args=(conn,), daemon=True).start()
        except socket.timeout:
            continue
    srv.close()
    if sock_path.exists():
        sock_path.unlink()
    print("[gs3d_server] Shutdown cleanly.", flush=True)


if __name__ == "__main__":
    main()
