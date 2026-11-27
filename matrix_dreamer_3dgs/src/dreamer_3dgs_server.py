"""Official DreamerV3 Multimodal (Original 3DGS RGB + Dual-Airy BEV + Proprioception)
Trainer & Live Online RL Policy Server for MATRiX v1.1.2 M1 Official [Stair].

Modes:
  --mode pretrain : Stage 1 offline WM + Actor-Critic pre-training on MATRiX+3DGS episodes
  --mode online   : Stage 2 live Online DreamerV3 RL closed-loop via Unix socket /tmp/m3dgs/dreamer.sock
  --mode eval     : Stage 3 deterministic policy server for full-course MATRiX+3DGS eval
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Point to read-only official dreamerv3 repo (never modified)
DREAMER_ROOT = os.environ.get("DREAMER_DIR", os.environ.get("DREAMER_ROOT", "/content/dreamerv3"))
if DREAMER_ROOT not in sys.path:
    sys.path.insert(0, DREAMER_ROOT)

import elements
import embodied
import ruamel.yaml as yaml
from dreamerv3.agent import Agent


OBS_SPACE = {
    "rgb": elements.Space(np.uint8, (64, 64, 3)),
    "bev_geo": elements.Space(np.uint8, (64, 64, 3)),
    "bev_aux": elements.Space(np.uint8, (64, 64, 3)),
    "state": elements.Space(np.float32, (13,)),
    "reward": elements.Space(np.float32, ()),
    "is_first": elements.Space(bool, ()),
    "is_last": elements.Space(bool, ()),
    "is_terminal": elements.Space(bool, ()),
}
ACT_SPACE = {
    "action": elements.Space(np.float32, (2,), -1.0, 1.0),
}

# Binary protocol for live MATRiX worker -> DreamerV3 policy server:
# Request:
#   header: <B I f B B B  (cmd_type: u8, worker_id: u32, reward: f32, is_first: u8, is_last: u8, is_terminal: u8) = 12 bytes
#   body:   rgb (64*64*3 u8) + bev (64*64*6 u8) + state (13 f32) + prev_action (2 f32)
#           = 12288 + 24576 + 52 + 8 = 36924 bytes (total = 36936 bytes)
# Response:
#   <2f  (a_vx, a_wz) = 8 bytes
HDR_FMT = "<BIfBBB"
HDR_SIZE = struct.calcsize(HDR_FMT)
RGB_BYTES = 64 * 64 * 3
BEV_BYTES = 64 * 64 * 6
STATE_BYTES = 13 * 4
ACT_BYTES = 2 * 4
BODY_SIZE = RGB_BYTES + BEV_BYTES + STATE_BYTES + ACT_BYTES


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def build_agent(logdir: Path, size: str = "size25m", batch_size: int = 16, batch_length: int = 64,
                platform: str = "cuda", compute_dtype: str = "bfloat16", seed: int = 42,
                policy_mode_eval: bool = False, lr: float = 4e-5):
    cfg_path = Path(DREAMER_ROOT) / "dreamerv3" / "configs.yaml"
    raw = yaml.YAML(typ="safe").load(cfg_path.read_text())
    cfg = elements.Config(raw["defaults"])
    if size in raw:
        cfg = cfg.update(raw[size])
    cfg = cfg.update({
        "logdir": str(logdir),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "batch_length": int(batch_length),
        "report_length": min(32, int(batch_length)),
        "replay_context": 0,
        "jax.platform": platform,
        "jax.compute_dtype": compute_dtype,
        "jax.prealloc": False,
        "jax.jit": True,
        "agent.imag_length": 15,
        "agent.horizon": 200,
        "agent.opt.lr": float(lr),
        "agent.opt.warmup": 500,
        "agent.report": False,
    })
    agent_cfg = elements.Config(
        **cfg.agent,
        logdir=cfg.logdir,
        seed=cfg.seed,
        jax=cfg.jax,
        batch_size=cfg.batch_size,
        batch_length=cfg.batch_length,
        replay_context=cfg.replay_context,
        report_length=cfg.report_length,
        replica=0,
        replicas=1,
    )
    return Agent(OBS_SPACE, ACT_SPACE, agent_cfg), cfg


def load_npz_into_replay(replay: embodied.Replay, data_dirs: list[str], max_episodes: int = 0) -> tuple[int, int]:
    files = []
    for d in data_dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "*.npz"))))
    if max_episodes > 0:
        files = files[:max_episodes]
    n_eps, n_steps = 0, 0
    for wid, fp in enumerate(files):
        try:
            ep = np.load(fp, allow_pickle=False)
            rgb = ep["rgb"]
            bev = ep["bev"]
            state = ep["state"]
            act = ep["action"]
            rew = ep["reward"]
            first = ep["is_first"]
            last = ep["is_last"]
            term = ep["is_terminal"]
            T = len(rgb)
            if T < 4:
                continue
            worker_slot = 1000 + (wid % 64)
            for t in range(T):
                step = {
                    "rgb": rgb[t],
                    "bev_geo": bev[t, :, :, :3],
                    "bev_aux": bev[t, :, :, 3:6],
                    "state": state[t].astype(np.float32),
                    "action": act[t].astype(np.float32),
                    "reward": np.float32(rew[t]),
                    "is_first": bool(first[t] or t == 0),
                    "is_last": bool(last[t] or t == T - 1),
                    "is_terminal": bool(term[t]),
                }
                replay.add(step, worker=worker_slot)
            n_eps += 1
            n_steps += T
        except Exception as e:
            print(f"[replay] skip {fp}: {e}", flush=True)
    return n_eps, n_steps


def make_batch_iterator(agent: Agent, replay: embodied.Replay, batch_size: int, batch_length: int,
                        offline_replay: embodied.Replay | None = None, online_frac: float = 0.25):
    from functools import partial as bind
    if offline_replay is None:
        fn = bind(replay.sample, batch_size, "train")
        stream = embodied.streams.Stateless(fn)
        stream = embodied.streams.Consec(stream, length=batch_length, consec=1, prefix=0, strict=True, contiguous=True)
    else:
        n_on = max(1, min(batch_size - 1, int(round(batch_size * online_frac))))
        n_off = batch_size - n_on
        s_on = embodied.streams.Consec(embodied.streams.Stateless(bind(replay.sample, n_on, "train")),
                                       length=batch_length, consec=1, prefix=0, strict=True, contiguous=True)
        s_off = embodied.streams.Consec(embodied.streams.Stateless(bind(offline_replay.sample, n_off, "train")),
                                        length=batch_length, consec=1, prefix=0, strict=True, contiguous=True)
        it_on, it_off = iter(s_on), iter(s_off)
        def _mix():
            a, b = next(it_on), next(it_off)
            return {k: np.concatenate([a[k], b[k]], axis=0) for k in a}
        stream = embodied.streams.Stateless(_mix)
    stream = agent.stream(stream)
    return iter(stream)


def save_checkpoint(agent: Agent, ckpt_path: Path, meta: dict):
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    payload = {"agent": agent.save(), "meta": meta}
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(ckpt_path)


def load_checkpoint(agent: Agent, ckpt_path: Path) -> dict:
    with open(ckpt_path, "rb") as f:
        payload = pickle.load(f)
    agent.load(payload["agent"])
    return payload.get("meta", {})


def save_openloop_strip(report_mets: dict, out_dir: Path, step: int):
    for key in ("openloop/rgb", "openloop/bev_geo"):
        if key not in report_mets:
            continue
        vid = np.asarray(report_mets[key])  # (T, H, B*W, 3) uint8
        if vid.ndim != 4 or vid.shape[-1] != 3:
            continue
        # Pick 8 evenly spaced frames across context + open-loop imagination
        T = min(vid.shape[0], 32)
        idxs = np.linspace(0, T - 1, 8, dtype=int)
        # Take first 2 batch columns for compact visual inspection
        W_one = vid.shape[2] // max(1, min(6, vid.shape[2] // 68))
        crop = vid[idxs, :, :W_one * 2, :]
        strip = np.concatenate([crop[i] for i in range(len(idxs))], axis=0)
        tag = key.replace("/", "_")
        Image.fromarray(strip).save(out_dir / f"{tag}_u{step:06d}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke_cpu", "pretrain", "online", "eval"], required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--data-dirs", nargs="*", default=[])
    ap.add_argument("--load-ckpt", default="")
    ap.add_argument("--size", default="size25m")
    ap.add_argument("--compute-dtype", default="bfloat16")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--batch-length", type=int, default=64)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--train-ratio", type=float, default=64.0)
    ap.add_argument("--online-frac", type=float, default=0.25)
    ap.add_argument("--min-online-steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--online-duration-s", type=int, default=5400)
    ap.add_argument("--sock", default="/tmp/m3dgs/dreamer.sock")
    ap.add_argument("--save-every-s", type=int, default=300)
    ap.add_argument("--replay-capacity", type=int, default=80000)
    args = ap.parse_args()

    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    metrics_f = logdir / "metrics.jsonl"

    if args.mode == "smoke_cpu":
        agent, _ = build_agent(logdir, size="size1m", batch_size=2, batch_length=16, platform="cpu", compute_dtype="float32")
        replay = embodied.Replay(length=16, capacity=2000, chunksize=64, online=True)
        for t in range(40):
            replay.add({
                "rgb": np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8),
                "bev_geo": np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8),
                "bev_aux": np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8),
                "state": np.zeros((13,), dtype=np.float32),
                "action": np.zeros((2,), dtype=np.float32),
                "reward": np.float32(0.1),
                "is_first": t == 0,
                "is_last": t == 39,
                "is_terminal": False,
            }, worker=0)
        it = make_batch_iterator(agent, replay, 2, 16)
        carry = agent.init_train(2)
        for _ in range(2):
            carry, _, mets = agent.train(carry, next(it))
        pcarry = agent.init_policy(1)
        obs1 = {
            "rgb": np.zeros((1, 64, 64, 3), dtype=np.uint8),
            "bev_geo": np.zeros((1, 64, 64, 3), dtype=np.uint8),
            "bev_aux": np.zeros((1, 64, 64, 3), dtype=np.uint8),
            "state": np.zeros((1, 13), dtype=np.float32),
            "reward": np.zeros((1,), dtype=np.float32),
            "is_first": np.array([True], dtype=bool),
            "is_last": np.array([False], dtype=bool),
            "is_terminal": np.array([False], dtype=bool),
        }
        pcarry, act, _ = agent.policy(pcarry, obs1, mode="eval")
        print("SMOKE_CPU_OK:", {k: round(float(v), 4) for k, v in mets.items() if np.ndim(v) == 0 and k.startswith("loss/")}, "act=", np.asarray(act["action"]))
        return

    agent, _ = build_agent(logdir, size=args.size, batch_size=args.batch_size, batch_length=args.batch_length,
                           platform="cuda", compute_dtype=args.compute_dtype, lr=args.lr)
    meta = {"updates": 0, "online_steps": 0}
    if args.load_ckpt and Path(args.load_ckpt).exists():
        meta = load_checkpoint(agent, Path(args.load_ckpt))
        print(f"[dreamer] Loaded checkpoint {args.load_ckpt}: {meta}", flush=True)

    # ---------------- STAGE 1: OFFLINE PRETRAIN ----------------
    if args.mode == "pretrain":
        replay = embodied.Replay(length=args.batch_length, capacity=args.replay_capacity, chunksize=1024, online=False)
        n_eps, n_steps = load_npz_into_replay(replay, args.data_dirs)
        print(f"[pretrain] Loaded {n_eps} episodes ({n_steps:,} steps, replay_items={len(replay):,})", flush=True)
        assert len(replay) > 0, "Replay empty!"
        it = make_batch_iterator(agent, replay, args.batch_size, args.batch_length)
        carry = agent.init_train(args.batch_size)
        t0 = time.time()
        last_save = t0
        start_u = int(meta.get("updates", 0))
        for u in range(1, args.updates + 1):
            batch = next(it)
            carry, _, mets = agent.train(carry, batch)
            cur_u = start_u + u
            if u == 1 or u % 100 == 0 or u == args.updates:
                row = {"mode": "pretrain", "update": cur_u, "elapsed_s": round(time.time() - t0, 1)}
                for k, v in mets.items():
                    if np.ndim(v) == 0:
                        row[k] = round(float(v), 5)
                with open(metrics_f, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"[pretrain] u={cur_u} ({u/(max(time.time()-t0,1e-3)):.1f} upd/s) "
                    f"rgb={row.get('loss/rgb', 0):.3f} bev={row.get('loss/bev_geo', 0):.3f} "
                    f"rew={row.get('loss/rew', 0):.3f} dyn={row.get('loss/dyn', 0):.3f} "
                    f"pol={row.get('loss/policy', 0):.3f} val={row.get('loss/value', 0):.3f}",
                    flush=True,
                )
            if time.time() - last_save >= args.save_every_s or u == args.updates:
                meta["updates"] = cur_u
                save_checkpoint(agent, logdir / "latest.pkl", meta)
                last_save = time.time()
        print(f"[pretrain] Finished {args.updates} updates -> {logdir / 'latest.pkl'}", flush=True)
        return

    # ---------------- STAGE 2 / STAGE 3: LIVE POLICY + ONLINE RL SERVER ----------------
    is_online = (args.mode == "online")
    replay = None
    it = None
    train_carry = None
    report_carry = None
    offline_replay = None
    off_it = None
    if is_online:
        replay = embodied.Replay(length=args.batch_length, capacity=max(10000, args.replay_capacity // 2), chunksize=512, online=True)
        offline_replay = embodied.Replay(length=args.batch_length, capacity=args.replay_capacity, chunksize=1024, online=False)
        if args.data_dirs:
            n_eps, n_steps = load_npz_into_replay(offline_replay, args.data_dirs)
            print(f"[online] Seeded offline_replay with {n_eps} episodes ({n_steps:,} steps, items={len(offline_replay):,})", flush=True)
        train_carry = agent.init_train(args.batch_size)

    jax_lock = threading.Lock()
    stop_flag = threading.Event()
    worker_carries = {}
    online_counter = {"steps": int(meta.get("online_steps", 0)), "updates": int(meta.get("updates", 0)), "pending_steps": 0}

    sock_path = Path(args.sock)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(str(sock_path), 0o666)
    srv.listen(16)

    def trainer_loop():
        nonlocal train_carry, it, off_it
        t_start = time.time()
        last_save = t_start
        steps_per_update = max(1.0, (args.batch_size * args.batch_length) / max(args.train_ratio, 1.0))
        n_on = max(1, min(args.batch_size - 1, int(round(args.batch_size * args.online_frac))))
        min_on = max(n_on * 2, int(args.min_online_steps))
        print(
            f"[online_trainer] Active ({int(round(100*n_on/args.batch_size))}/{int(round(100*(args.batch_size-n_on)/args.batch_size))} dual-replay): "
            f"train_ratio={args.train_ratio}, min_online_steps={min_on} -> 1 batch ({args.batch_size}x{args.batch_length}) per {steps_per_update:.2f} live env steps",
            flush=True,
        )
        use_off = offline_replay if (offline_replay is not None and len(offline_replay) >= args.batch_size) else None
        while not stop_flag.is_set():
            if time.time() - t_start >= args.online_duration_s:
                stop_flag.set()
                break
            if online_counter["pending_steps"] < steps_per_update:
                time.sleep(0.05)
                continue
            has_on = len(replay) >= min_on
            if not has_on:
                time.sleep(0.2)
                continue
            if it is None:
                it = make_batch_iterator(agent, replay, args.batch_size, args.batch_length, offline_replay=use_off, online_frac=args.online_frac)
            online_counter["pending_steps"] -= steps_per_update
            batch = next(it)
            with jax_lock:
                train_carry, _, mets = agent.train(train_carry, batch)
            online_counter["updates"] += 1
            cur_u = online_counter["updates"]
            if cur_u % 50 == 0:
                row = {
                    "mode": "online",
                    "update": cur_u,
                    "online_steps": online_counter["steps"],
                    "replay_items": len(replay),
                    "elapsed_s": round(time.time() - t_start, 1),
                }
                for k, v in mets.items():
                    if np.ndim(v) == 0:
                        row[k] = round(float(v), 5)
                with open(metrics_f, "a") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"[online] u={cur_u} live_steps={online_counter['steps']} "
                    f"rgb={row.get('loss/rgb', 0):.3f} bev={row.get('loss/bev_geo', 0):.3f} "
                    f"rew={row.get('loss/rew', 0):.3f} pol={row.get('loss/policy', 0):.3f}",
                    flush=True,
                )
            if time.time() - last_save >= args.save_every_s:
                meta["updates"] = cur_u
                meta["online_steps"] = online_counter["steps"]
                with jax_lock:
                    save_checkpoint(agent, logdir / "latest.pkl", meta)
                last_save = time.time()
        meta["updates"] = online_counter["updates"]
        meta["online_steps"] = online_counter["steps"]
        with jax_lock:
            save_checkpoint(agent, logdir / "latest.pkl", meta)
        print(f"[online_trainer] Final checkpoint saved ({meta})", flush=True)

    if is_online:
        threading.Thread(target=trainer_loop, daemon=True).start()

    pol_mode = "train" if is_online else "eval"
    # Pre-compile JAX policy before accepting live MATRiX sockets
    _wc = agent.init_policy(1)
    _wo = {
        "rgb": np.zeros((1, 64, 64, 3), dtype=np.uint8),
        "bev_geo": np.zeros((1, 64, 64, 3), dtype=np.uint8),
        "bev_aux": np.zeros((1, 64, 64, 3), dtype=np.uint8),
        "state": np.zeros((1, 13), dtype=np.float32),
        "reward": np.zeros((1,), dtype=np.float32),
        "is_first": np.array([True], dtype=bool),
        "is_last": np.array([False], dtype=bool),
        "is_terminal": np.array([False], dtype=bool),
    }
    _wc, _, _ = agent.policy(_wc, _wo, mode=pol_mode)
    print(f"[dreamer_server] Warmed up policy JIT (mode={args.mode}, policy_mode={pol_mode})", flush=True)
    print(f"[dreamer_server] Listening on {args.sock} (mode={args.mode}, policy_mode={pol_mode})", flush=True)

    def handle(conn: socket.socket):
        try:
            while not stop_flag.is_set():
                hdr = recv_exact(conn, HDR_SIZE)
                if hdr is None:
                    break
                cmd_type, wid, rew, is_first, is_last, is_term = struct.unpack(HDR_FMT, hdr)
                if cmd_type == 255:
                    stop_flag.set()
                    conn.sendall(struct.pack("<2f", 0.0, 0.0))
                    break
                body = recv_exact(conn, BODY_SIZE)
                if body is None:
                    break
                o0 = RGB_BYTES
                o1 = o0 + BEV_BYTES
                o2 = o1 + STATE_BYTES
                rgb = np.frombuffer(body[:o0], dtype=np.uint8).reshape(64, 64, 3).copy()
                bev = np.frombuffer(body[o0:o1], dtype=np.uint8).reshape(64, 64, 6).copy()
                state = np.frombuffer(body[o1:o2], dtype=np.float32).copy()
                prev_act = np.frombuffer(body[o2:], dtype=np.float32).copy()

                obs_batch = {
                    "rgb": rgb[None],
                    "bev_geo": bev[:, :, :3][None],
                    "bev_aux": bev[:, :, 3:6][None],
                    "state": state[None],
                    "reward": np.array([rew], dtype=np.float32),
                    "is_first": np.array([bool(is_first)], dtype=bool),
                    "is_last": np.array([bool(is_last)], dtype=bool),
                    "is_terminal": np.array([bool(is_term)], dtype=bool),
                }
                with jax_lock:
                    if wid not in worker_carries or is_first:
                        worker_carries[wid] = agent.init_policy(1)
                    worker_carries[wid], act_dict, _ = agent.policy(worker_carries[wid], obs_batch, mode=pol_mode)
                act_np = np.clip(np.asarray(act_dict["action"][0], dtype=np.float32), -1.0, 1.0)
                conn.sendall(struct.pack("<2f", float(act_np[0]), float(act_np[1])))

                if is_online:
                    replay.add({
                        "rgb": rgb,
                        "bev_geo": bev[:, :, :3],
                        "bev_aux": bev[:, :, 3:6],
                        "state": state,
                        "action": act_np,
                        "reward": np.float32(rew),
                        "is_first": bool(is_first),
                        "is_last": bool(is_last),
                        "is_terminal": bool(is_term),
                    }, worker=int(wid))
                    online_counter["steps"] += 1
                    online_counter["pending_steps"] += 1
        except Exception as e:
            print(f"[dreamer_server] worker error: {e}", flush=True)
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
    print("[dreamer_server] Shutdown cleanly.", flush=True)


if __name__ == "__main__":
    main()
