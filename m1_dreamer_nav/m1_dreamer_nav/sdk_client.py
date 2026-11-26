"""Subprocess client for the C++17 M1 DreamerV3 SDK bridge (Walk + Stair + 50Hz IMU/MC)."""
from __future__ import annotations

import json
import math
import subprocess
import threading
import time
from typing import Any, Dict, Optional


class M1SdkBridgeClient:
    def __init__(
        self,
        executable: str,
        log_path: str,
        ip: str = "192.168.168.168",
        port: str = "8082",
        max_vx_fwd: float = 0.45,
        max_vx_rev: float = 0.20,
        max_wz: float = 0.60,
        watchdog_ms: int = 450,
        imu_hz: int = 50,
        use_move_velocity: bool = True,
    ):
        self.lock = threading.Lock()
        self.state: Dict[str, Any] = {}
        self.results: Dict[int, bool] = {}
        self.sequence = 0
        self.use_move_velocity = bool(use_move_velocity)
        self.log = open(log_path, "a", encoding="utf-8")

        cmd = [
            executable,
            "--ip", str(ip),
            "--port", str(port),
            "--max-vx", f"{max_vx_fwd:.3f}",
            "--max-rev", f"{max_vx_rev:.3f}",
            "--max-wz", f"{max_wz:.3f}",
            "--watchdog-ms", str(int(watchdog_ms)),
            "--imu-hz", str(int(imu_hz)),
        ]
        if not use_move_velocity:
            cmd.append("--normalized-move")

        try:
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                bufsize=1,
            )
        except Exception:
            self.log.close()
            raise

        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()

    def _read_loop(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            kind = msg.get("kind")
            with self.lock:
                if kind == "state":
                    msg["received_at"] = time.monotonic()
                    self.state = msg
                elif kind == "send_result":
                    self.results[int(msg["token"])] = bool(msg.get("sent", False))
                    while len(self.results) > 64:
                        self.results.pop(next(iter(self.results)))

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            st = dict(self.state)
        st["process_alive"] = self.process.poll() is None
        st["transport_fresh"] = (time.monotonic() - st.get("received_at", -math.inf)) < 0.5
        st["usable"] = bool(
            st["process_alive"]
            and st["transport_fresh"]
            and st.get("connected")
            and st.get("ready")
            and st.get("tilt_ok", True)
            and st.get("state_age", math.inf) < 2.0
        )
        return st

    def _send(self, op: str, *args: float) -> int:
        assert self.process.stdin is not None
        self.sequence += 1
        line = f"{self.sequence} {op}"
        if args:
            line += " " + " ".join(f"{float(v):.6f}" for v in args)
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        return self.sequence

    def claim(self) -> int:
        return self._send("claim")

    def enter_stair_mode(self) -> int:
        return self._send("stair")

    def enter_walk_mode(self) -> int:
        return self._send("walk")

    def move(self, vx: float, wz: float) -> int:
        op = "move_vel" if self.use_move_velocity else "move"
        return self._send(op, vx, wz)

    def zero(self) -> int:
        return self._send("zero")

    def release(self) -> int:
        return self._send("release")

    def wait_result(self, token: int, timeout_s: float = 0.5) -> Optional[bool]:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            with self.lock:
                if token in self.results:
                    return self.results.pop(token)
            time.sleep(0.01)
        return None

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self._send("quit")
                assert self.process.stdin is not None
                self.process.stdin.close()
                self.process.wait(timeout=2.0)
            except Exception:
                self.process.terminate()
                try:
                    self.process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.reader.join(timeout=1.0)
        if self.process.stdout and not self.process.stdout.closed:
            self.process.stdout.close()
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        self.log.close()
