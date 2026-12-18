"""Run one isolated native simulator for the station-refinement pilot."""
import argparse
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent/'wam_nav/scripts'))
from run_render_benchmark import launch_kit, send


def run(args):
    out = args.folder/f'eval_{args.case_index}'
    out.mkdir(exist_ok=True)
    launch = out/'kit'
    launch.mkdir(exist_ok=False)
    process = launch_kit(launch, args.gpu, args.port, threads=4)
    began, full, submitted = time.monotonic(), None, False
    try:
        while True:
            if (out/'error.json').exists():
                raise RuntimeError((out/'error.json').read_text())
            if (out/'result.json').exists():
                return
            if process.poll() is not None:
                raise RuntimeError('Kit exited')
            if not submitted:
                with socket.socket() as probe:
                    probe.settimeout(.2)
                    ready = probe.connect_ex(('127.0.0.1', args.port)) == 0
                if 'isaacsim.exp.full-' in (launch/'isaac.log').read_text(errors='replace'):
                    full = full or time.monotonic()
                if ready and full and time.monotonic()-full >= 5:
                    paths = [str(ROOT), str(ROOT.parent/'wam_nav')]
                    code = ('import sys,asyncio\n' + f'sys.path[:0]={paths!r}\n' +
                        'from rgbnav.relative_refinement_runtime import run\n' +
                        f'relative_job=asyncio.ensure_future(run({str(args.folder)!r},{args.case_index},{args.policy_port}))\n')
                    (launch/'submission.log').write_text(send(args.port, code))
                    submitted = True
            if time.monotonic()-began > 3600:
                raise TimeoutError('Station refinement Kit bound exceeded')
            time.sleep(2)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=20)
        except Exception:
            process.kill()
            process.wait(timeout=20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    for key in ['case-index', 'gpu', 'port', 'policy-port']:
        parser.add_argument('--'+key, type=int, required=True)
    run(parser.parse_args())
