"""Zero-JAX pure-NumPy/SciPy perception bridge (100% bit-for-bit identical BEV to matrix_nav_r12)."""
from collections import deque
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import correlate, maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation
import zenoh

from sensors import Reader, motion


def load_env_config(path: str | Path = "/content/nav/nav4/config/env.json") -> dict:
    return json.loads(Path(path).read_text())


def bev_xy_np(cfg: dict) -> np.ndarray:
    b = cfg["bev"]
    i = np.arange(0, b["size"])
    j = np.arange(0, b["size"])
    x, y = np.meshgrid(-b["rear"] + (i + 0.5) * b["res"], -b["size"] * b["res"] / 2 + (j + 0.5) * b["res"], indexing="ij")
    return np.stack([x, y], -1).astype(np.float32)


def encode_np(bev: np.ndarray, cfg: dict) -> np.ndarray:
    b = cfg["bev"]
    scale = np.asarray(b["scale"], dtype=np.float32)
    offset = np.asarray(b["offset"], dtype=np.float32)
    return (np.clip(bev * scale + offset, 0.0, 1.0) * 255.0).astype(np.uint8)


def measured_opening_np(height: np.ndarray, keep: np.ndarray, size: int) -> np.ndarray:
    lo = minimum_filter(np.where(keep, height, np.inf), size=size, mode="constant", cval=np.inf)
    ground = maximum_filter(np.where(keep, lo, -np.inf), size=size, mode="constant", cval=-np.inf)
    return np.where(keep, ground, 0.0).astype(np.float32)


def _neighbours(x: np.ndarray) -> list[np.ndarray]:
    p = np.pad(x, ((1, 1), (1, 1)), mode="edge")
    n, m = x.shape
    return [p[1 + i:1 + i + n, 1 + j:1 + j + m] for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def support_mask_np(height: np.ndarray, known: np.ndarray, obstacle: np.ndarray, cfg: dict) -> np.ndarray:
    t, res = cfg["terrain"], float(cfg["bev"]["res"])
    near = _neighbours(known)
    nh = _neighbours(height)
    stack = np.stack([height] + [np.where(k, v, height) for v, k in zip(nh, near)], axis=-1)
    h = np.sort(stack, axis=-1)[..., 4]
    diff = [np.where(k & known, v - h, 0.0) for v, k in zip(_neighbours(h), near)]
    step = np.max(np.abs(np.stack(diff, axis=0)), axis=0)
    for plus, minus in ((6, 1), (4, 3)):
        jump = np.where(known & near[plus] & near[minus], np.abs(diff[plus] - diff[minus]), 0.0)
        step = np.maximum(step, jump)
    radius = float(t["grade_baseline_m"]) / 2.0
    r = int(math.ceil(radius / res))
    u, v = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32) * res
    disc = (u * u + v * v <= radius * radius + 1e-9).astype(np.float32)
    kf = known.astype(np.float32)
    kh = np.where(known, h, 0.0).astype(np.float32)
    n   = correlate(kf, disc, mode="constant", cval=0.0)
    sx  = correlate(kf, u * disc, mode="constant", cval=0.0)
    sy  = correlate(kf, v * disc, mode="constant", cval=0.0)
    sxx = correlate(kf, u * u * disc, mode="constant", cval=0.0)
    syy = correlate(kf, v * v * disc, mode="constant", cval=0.0)
    sxy = correlate(kf, u * v * disc, mode="constant", cval=0.0)
    sz  = correlate(kh, disc, mode="constant", cval=0.0)
    sxz = correlate(kh, u * disc, mode="constant", cval=0.0)
    syz = correlate(kh, v * disc, mode="constant", cval=0.0)
    den = np.maximum(n, 1.0)
    xx, yy, xy = sxx - sx * sx / den, syy - sy * sy / den, sxy - sx * sy / den
    xz, yz = sxz - sx * sz / den, syz - sy * sz / den
    det = xx * yy - xy * xy
    eps_f = np.finfo(np.float32).eps
    good = (n >= 3.0) & (det > eps_f)
    det_s = np.where(good, det, 1.0)
    grade = np.hypot((yy * xz - xy * yz) / det_s, (xx * yz - xy * xz) / det_s)
    eps = 32.0 * eps_f
    return (known & good & (step <= float(t["max_step"]) + eps)
            & (grade <= math.tan(math.radians(float(t["max_grade_deg"]))) + eps)
            & (obstacle < float(t["collision_height"])))


def cloud(raw):
    r = Reader(raw)
    start = r.header()
    h, w, n = r.take("III", 4)
    fields = {}
    for _ in range(n):
        name = r.string()
        fields[name] = (r.take("I", 4)[0], r.take("B", 1)[0], r.take("I", 4)[0])
    order = ">" if r.take("B", 1)[0] else "<"
    point, row, size = r.take("III", 4)
    if size != row * h or row < w * point or len(raw) < r.pos + size:
        raise ValueError("invalid PointCloud2 strides")
    def column(name, fmt, kind):
        offset, actual, count = fields[name]
        assert actual == kind and count == 1
        return np.ndarray((h, w), order + fmt, raw, r.pos + offset, (row, point))
    return (np.stack([column(k, "f4", 7) for k in "xyz"], -1),
            column("timestamp", "f8", 8), start)


class Stream:
    def __init__(self):
        cfg = zenoh.Config()
        cfg.insert_json5("mode", "\"client\"")
        cfg.insert_json5("connect/endpoints", "[\"tcp/127.0.0.1:7447\"]")
        self.session = zenoh.open(cfg)
        self.odom, self.imu = deque(maxlen=500), deque(maxlen=1800)
        self.latest = {}
        self.epoch_offset = time.time() - time.monotonic()
        self.subs = [self.session.declare_subscriber("rt/" + name, self.receive)
                     for name in ("front_lidar", "rear_lidar", "imu", "odom")]

    def receive(self, sample):
        received = time.monotonic()
        name = str(sample.key_expr).split("/")[-1]
        raw = sample.payload.to_bytes()
        if name.endswith("lidar"):
            self.latest[name] = received, raw
        else:
            row = (received, *motion(raw, name == "odom"))
            getattr(self, name).append(row)

    def close(self):
        for sub in self.subs:
            sub.undeclare()
        self.session.close()


def sensor_pose(sensor):
    angles = sensor["rotation"]
    rotation = Rotation.from_euler("xyz", [-angles["roll"], -angles["pitch"], angles["yaw"]], degrees=True)
    return rotation.as_matrix(), np.array([sensor["position"][k] for k in "xyz"])


class Memory:
    def __init__(self, cfg, sensors):
        self.cfg = cfg
        self.mount = {name: sensor_pose(sensors[key]) for name, key in
                      [("front_lidar", "lidar"), ("rear_lidar", "rear_lidar")]}
        self.res, self.size = cfg["bev"]["res"], cfg["memory"]["size"]
        self.local = bev_xy_np(cfg)
        self.gsize = int(cfg["sensor"]["ground_opening"])
        self.clear()

    def clear(self):
        shape = (self.size, self.size)
        self.low, self.high = np.zeros(shape, "f"), np.zeros(shape, "f")
        self.tag = np.full(shape + (2,), -2147483648, "i")
        self.seen = np.full(shape, -np.inf)
        self.previous = None
        self.last_frame = {}
        self.last_base_clearance = 0.50
        self.last_steep = False
        self.last_front_unk = 0.0

    def update(self, stream, pose, stamp, yaw):
        hist = list(stream.odom)
        wall = np.array([a[0] for a in hist])
        stamps = np.array([a[1] for a in hist])
        poses = np.array([a[2] for a in hist])
        clouds, capture = [], []
        ages = []
        for name, (recv, raw) in list(stream.latest.items()):
            if self.last_frame.get(name) == recv:
                continue
            xyz, ts, start = cloud(raw)
            self.last_frame[name] = recv
            mat, trans = self.mount[name]
            for chunk in np.array_split(np.arange(len(xyz)), 10):
                t = float(np.median(ts[chunk])) - stream.epoch_offset
                i = int(np.searchsorted(wall, t))
                if not 0 < i < len(wall) or wall[i] - wall[i - 1] > 0.2:
                    continue
                u = (t - wall[i - 1]) / (wall[i] - wall[i - 1])
                p0, p1 = poses[i - 1:i + 1]
                quat = (1 - u) * p0[3:] + u * p1[3:] * np.sign(p0[3:] @ p1[3:])
                loc = (1 - u) * p0[:3] + u * p1[:3]
                acq = (1 - u) * stamps[i - 1] + u * stamps[i]
                b = xyz[chunk].reshape(-1, 3)
                good = np.isfinite(b).all(1) & (np.max(abs(b), axis=1) < 12)
                b = b[good] @ mat.T + trans
                b = b[(abs(b[:, 0]) > 0.55) | (abs(b[:, 1]) > 0.34)]
                b = b[b[:, 2] <= 0.85 + 0.65 * np.hypot(b[:, 0], b[:, 1])]
                if len(b) == 0:
                    continue
                world = b @ Rotation.from_quat(quat).as_matrix().T + loc
                keep = np.max(abs(world[:, :2] - pose[:2]), axis=1) < (self.size / 2 - 1) * self.res
                world = world[keep]
                if len(world) > 0:
                    clouds.append(world)
                    capture.append(np.full(len(world), acq))
            ages.append(stamp - np.interp(np.median(ts) - stream.epoch_offset, wall, stamps))
        if clouds:
            pts, times = np.concatenate(clouds), np.concatenate(capture)
            ij = np.floor(pts[:, :2] / self.res).astype("i")
            idx = (ij[:, 0] % self.size) * self.size + ij[:, 1] % self.size
            lo = np.full(self.size ** 2, np.inf)
            acq = np.full(self.size ** 2, -np.inf)
            np.minimum.at(lo, idx, pts[:, 2])
            np.maximum.at(acq, idx, times)
            ids = np.flatnonzero(np.isfinite(lo))
            if len(ids) > 0:
                cell_ij = np.zeros((self.size ** 2, 2), "i")
                cell_ij[idx] = ij
                same = ((self.tag.reshape(-1, 2)[ids] == cell_ij[ids]).all(-1)
                        & ((stamp - self.seen.flat[ids]) < self.cfg["memory"]["seconds"]))
                merged_lo = np.where(same, np.minimum(self.low.flat[ids], lo[ids]), lo[ids])
                ref_lo = lo.copy()
                ref_lo[ids] = merged_lo
                in_band = pts[:, 2] <= ref_lo[idx] + 1.20
                hi = np.full(self.size ** 2, -np.inf)
                if np.any(in_band):
                    np.maximum.at(hi, idx[in_band], pts[in_band, 2])
                has_band = np.isfinite(hi[ids])
                upd = ids[has_band]
                if len(upd) > 0:
                    self.low.flat[upd] = merged_lo[has_band]
                    self.high.flat[upd] = hi[upd]
                    self.seen.flat[upd] = acq[upd]
                    self.tag.reshape(-1, 2)[upd] = cell_ij[upd]
        c, s = np.cos(yaw), np.sin(yaw)
        world = self.local @ np.array([[c, s], [-s, c]]) + pose[:2]
        ij = np.floor(world / self.res).astype("i")
        a, b = ij[..., 0] % self.size, ij[..., 1] % self.size
        age = np.clip((stamp - self.seen[a, b]) / self.cfg["memory"]["seconds"], 0, 1)
        known = (self.tag[a, b] == ij).all(-1) & (age < 1)
        lo, hi = self.low[a, b], self.high[a, b]
        opened = measured_opening_np(lo.astype("f"), known, self.gsize)
        ring = known & (np.linalg.norm(self.local, axis=-1) < 0.95)
        z0 = float(np.median(opened[ring])) if ring.any() else float(pose[2] - 0.50)
        self.last_base_clearance = float(pose[2] - z0)

        lx, ly = self.local[..., 0], self.local[..., 1]
        f_near = known & (lx >= 0.35) & (lx <= 0.75) & (np.abs(ly) <= 0.35)
        a_near = known & (lx >= -0.75) & (lx <= -0.35) & (np.abs(ly) <= 0.35)
        f_far  = known & (lx >= 0.55) & (lx <= 1.05) & (np.abs(ly) <= 0.35)
        a_far  = known & (lx >= -1.05) & (lx <= -0.55) & (np.abs(ly) <= 0.35)
        steep_near = bool(f_near.any() and a_near.any() and abs(float(np.median(opened[f_near]) - np.median(opened[a_near]))) > 0.157)
        steep_far  = bool(f_far.any() and a_far.any() and abs(float(np.median(opened[f_far]) - np.median(opened[a_far]))) > 0.228)
        self.last_steep = steep_near or steep_far
        fbox = (lx >= 0.50) & (lx <= 2.25) & (np.abs(ly) <= 0.45)
        self.last_front_unk = float(np.mean(~known[fbox]))

        h = np.where(known, opened - z0, 0).astype("f")
        o = np.where(known, np.maximum(hi - opened, 0), 0).astype("f")
        sup = support_mask_np(h, known, o, self.cfg).astype("f")
        raw_bev = np.stack([h, o, sup, (~known).astype("f"), np.zeros_like(h), np.where(known, age, 1.0).astype("f")], axis=-1)
        image = encode_np(raw_bev, self.cfg)
        delayed = image if self.previous is None else self.previous
        self.previous = image
        return delayed, ages
