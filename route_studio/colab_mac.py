#!/usr/bin/env python3
"""Mac-local Colab launcher for nav4 R11 zero-privilege multi-route training.

Uses Mac's local `/Users/amiao/.local/bin/colab` CLI, pulls latest staged code & map pack from
`hpf@100.108.114.64:~/wang-sm/ATEC_NAV_WSM/research/exp_nav3`, runs budget-guarded Colab training,
saves artifacts locally under `route_studio/data/colab_runs/<name>/`, and mirrors results back to server.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
LOCAL_WORK = HERE / 'data' / 'colab_runs_home'
SERVER_HOST = 'hpf@100.108.114.64'
SERVER_REPO = '~/wang-sm/ATEC_NAV_WSM/research/exp_nav3'
SERVER_RUNS = '~/wang-sm/ATEC_NAV_WSM/research/nav4_colab/runs'
MAC_COLAB = Path('/Users/amiao/.local/bin/colab')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True, help='run name, e.g. r11_v9_multiroute_s0')
    p.add_argument('--seconds', type=int, required=True, help='training wall-clock seconds after warmup')
    p.add_argument('--budget', type=float, default=15.0, help='hard compute-unit budget cap')
    p.add_argument('--gpu', default='A100', choices=('A100', 'H100', 'L4'))
    p.add_argument('--server-map', default='data/trail_a_v9_custom', help='map dir relative to server exp_nav3')
    p.add_argument('--envs', type=int, default=512)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--train-ratio', type=int, help='override Dreamer train_ratio (e.g. 64 on H100)')
    p.add_argument('--model', default='size100m')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save-minutes', type=float, default=30.0)
    p.add_argument('--eval-minutes', type=float, default=60.0)
    p.add_argument('--r11', action='store_true', default=True, help='use R11 zero-privilege multi-route preset (default)')
    p.add_argument('--r10', action='store_true', help='use R10 single-route preset instead of R11')
    p.add_argument('--fast-a100', '--fast-h100', dest='fast_a100', action='store_true', default=True)
    p.add_argument('--weights', type=Path, help='optional init checkpoint path')
    p.add_argument('--no-mirror-server', action='store_true', help='skip mirroring completed run back to server')
    a = p.parse_args()

    if not MAC_COLAB.is_file():
        raise SystemExit(f'Mac colab CLI not found at {MAC_COLAB}')

    LOCAL_WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='nav4_mac_stage_') as tmp:
        stage_repo = Path(tmp) / 'exp_nav3'
        stage_map = Path(tmp) / 'map_pack'
        stage_repo.mkdir(parents=True)
        stage_map.mkdir(parents=True)

        print(f'[1/3] Pulling latest nav4 code & {a.server_map} from {SERVER_HOST}...', flush=True)
        subprocess.run(
            f"ssh {SERVER_HOST} 'cd {SERVER_REPO} && tar -cf - nav4/*.py nav4/config/*.json nav4/colab/*' "
            f"| tar -xf - -C {shutil_quote(stage_repo)}",
            shell=True,
            check=True,
        )
        subprocess.run(
            f"ssh {SERVER_HOST} 'cd {SERVER_REPO}/{a.server_map} && tar -chf - manifest.json forward routes 2>/dev/null || tar -chf - manifest.json forward' "
            f"| tar -xf - -C {shutil_quote(stage_map)}",
            shell=True,
            check=True,
        )

        env = os.environ.copy()
        env['COLAB'] = str(MAC_COLAB)
        env['NAV4_COLAB_HOME'] = str(LOCAL_WORK)

        cmd = [
            sys.executable,
            str(stage_repo / 'nav4/colab/launch.py'),
            '--map', str(stage_map),
            '--name', a.name,
            '--seconds', str(a.seconds),
            '--budget', str(a.budget),
            '--gpu', a.gpu,
            '--envs', str(a.envs),
            '--batch', str(a.batch),
            '--model', a.model,
            '--seed', str(a.seed),
            '--save-minutes', str(a.save_minutes),
            '--eval-minutes', str(a.eval_minutes),
        ]
        if a.train_ratio is not None:
            cmd += ['--train-ratio', str(a.train_ratio)]
        if a.r10:
            cmd.append('--r10')
        elif a.r11:
            cmd.append('--r11')
        if a.fast_a100:
            cmd.append('--fast-a100')
        if a.weights:
            cmd += ['--weights', str(a.weights.resolve())]

        print(f'[2/3] Launching Colab {a.gpu} training via Mac CLI (budget={a.budget} CU)...', flush=True)
        subprocess.run(cmd, env=env, check=True)

    run_dir = LOCAL_WORK / 'runs' / a.name
    if not a.no_mirror_server and run_dir.is_dir():
        print(f'[3/3] Mirroring completed run {a.name} to {SERVER_HOST}:{SERVER_RUNS}/{a.name}...', flush=True)
        subprocess.run(['ssh', SERVER_HOST, f'mkdir -p {SERVER_RUNS}/{a.name}'], check=True)
        subprocess.run(['rsync', '-rt', f'{run_dir}/', f'{SERVER_HOST}:{SERVER_RUNS}/{a.name}/'], check=True)
    print(f'Done! Local artifacts: {run_dir}', flush=True)


def shutil_quote(p: Path) -> str:
    import shlex
    return shlex.quote(str(p))


if __name__ == '__main__':
    main()
