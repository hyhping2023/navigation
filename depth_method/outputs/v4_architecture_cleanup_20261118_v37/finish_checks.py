"""Finish only offline checks; never launches navigation or inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

O = Path(__file__).resolve().parent
R = O.parents[2]
C = R/'depth_method/candidates/rgbd-v4-target-centered-v37'
P = R/'our_method/.venv/bin/python'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')


def status(value, **details):
    record = dict(status=value, **details)
    (O/'completion_status.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)


def run(label, command):
    status('running', step=label)
    with (O/(label+'.log')).open('w') as stream:
        result = subprocess.run(command, cwd=R, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        status('failed', step=label, returncode=result.returncode)
        raise SystemExit(result.returncode)


status('waiting_for_final_matching_engineering_gate')
gate = O/'engineering_04/engineering_gate.json'
while not gate.exists():
    time.sleep(2)
g = json.loads(gate.read_text())
assert g['synchronous_checks_passed'] and not g['blocking_failures'] and not g['skipped']
assert g['release_manifest_sha256'] == hashlib.sha256((C/'release.json').read_bytes()).hexdigest()
run('prepare_case12', [str(P), str(C/'run.py'), '--mode', 'prepare', '--output', str(O/'prepared_case12'),
                      '--case-id', 'kitchen20_12', '--gate-receipt', str(gate)])
run('scene_composition', ['docker', 'exec', 'team-gpu7', '/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',
    '/workspace/navigation/depth_method/compat/isaaclab3_sim62/scene_adapter.py', '--root',
    '/workspace/navigation', '--output', '/workspace/navigation/'+str((O/'prepared_case12').relative_to(R))])
run('integration', [str(P), str(O/'validate_integration.py')])
status('offline_checks_complete', navigation_runs=0, model_calls=0)
