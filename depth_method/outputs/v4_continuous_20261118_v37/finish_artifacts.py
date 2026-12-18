"""Build run evidence from the newly written case12 result."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
PYTHON = ROOT / 'our_method/.venv/bin/python'
CASE = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v37_20261118_v1/runs/kitchen20_12'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')


def run(name, *args):
    with (OUTPUT / (name + '.log')).open('x') as log:
        completed = subprocess.run([PYTHON, *args], cwd=ROOT, env=ENV,
                                   stdout=log, stderr=subprocess.STDOUT)
    return completed.returncode


if __name__ == '__main__':
    while not (CASE / 'completion_receipt.json').exists():
        state = json.loads((OUTPUT / 'status.json').read_text())
        if state['status'] == 'failed':
            raise RuntimeError(state)
        time.sleep(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {
            'runtime': pool.submit(run, 'runtime_audit', OUTPUT / 'audit_actual_case.py', '--case', CASE),
            'visual': pool.submit(run, 'visual_audit', OUTPUT / 'validate_visual_sources.py',
                                  '--case', CASE, '--renderer', OUTPUT / 'renderer'),
            'media': pool.submit(run, 'media', OUTPUT / 'build_actual_media.py', '--case', CASE,
                                 '--output', OUTPUT / 'actual.webm',
                                 '--label', 'ACTUAL v37 / original case12 board-to-sink'),
        }
        status = {name: job.result() for name, job in jobs.items()}
    (OUTPUT / 'artifact_jobs.json').write_text(json.dumps(status, indent=2) + '\n')
    print(json.dumps(status), flush=True)
    raise SystemExit(1 if any(status.values()) else 0)
