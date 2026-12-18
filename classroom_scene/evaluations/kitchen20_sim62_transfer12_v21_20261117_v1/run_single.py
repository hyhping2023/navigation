"""One preflight and one registered continuous case; no navigation retries."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
COMPAT = ROOT / 'depth_method/compat/isaaclab3_sim62'
GPU = 4
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
owned = []
logs = []
state = dict(case='kitchen20_12', attempts=1, automatic_retries=0,
             started_utc=datetime.now(timezone.utc).isoformat(), processes=[])


def save():
    tmp = OUT / 'single_status.tmp'
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(OUT / 'single_status.json')


def start(name, command, log):
    stream = log.open('w')
    logs.append(stream)
    proc = subprocess.Popen(command, env=ENV, stdout=stream,
                            stderr=subprocess.STDOUT, start_new_session=True)
    owned.append(proc)
    state['processes'].append(dict(role=name, pid=proc.pid, command=command))
    state['status'] = name
    save()
    return proc


def native(script, args, device):
    kit = f'--/renderer/activeGpu={GPU} --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false'
    command = ['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python', str(script),
               *map(str, args), '--device', device, '--kit_args=' + kit]
    return ['docker', 'exec', '--user', 'ubuntu', '-e', f'CUDA_VISIBLE_DEVICES={GPU}',
            '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1',
            '-e', 'PYTHONDONTWRITEBYTECODE=1', 'team-gpu7', 'bash', '-c',
            'source /home/ubuntu/isaaclab3-sim62.env\nexec ' + shlex.join(command)]


def ready(path, proc, timeout):
    began = time.monotonic()
    while not path.exists():
        if proc.poll() is not None:
            raise RuntimeError(f'{path.name} missing; process exit {proc.returncode}')
        if time.monotonic() - began > timeout:
            raise TimeoutError(str(path))
        time.sleep(.5)


try:
    assert json.loads((OUT / 'scene_adaptation.json').read_text())['passed']
    shared = OUT / 'shared_renderer'
    shared.mkdir(exist_ok=False)
    render = start('initializing_RTX', native(COMPAT / 'renderer_service.py', [
        '--output', shared, '--scene', OUT / 'scene_input.usda',
        '--camera-template', OUT / 'camera_bootstrap.json', '--backend', 'isaacsim_rtx',
        '--audit-body-poses'], 'cuda:0'), OUT / 'renderer.log')
    ready(shared / 'ready.json', render, 900)
    config = json.loads((shared / 'ready.json').read_text())
    assert config['passed'] and config['robot_visual_binding_version'] >= 3
    probe = start('native_preflight', native(ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v21/run_sim62.py',
        ['--output', OUT / 'preflight'], 'cpu'), OUT / 'preflight/isaac.log')
    if probe.wait() != 0:
        raise RuntimeError('Native preflight process failed')
    assert json.loads((OUT / 'preflight/native_preflight.json').read_text())['passed']
    semantics = start('initializing_semantics', [str(ROOT / 'our_method/.venv/bin/python'),
        str(OUT / 'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),
        '--round', str(OUT / 'runs'), '--gpu', '7', '--context-surfaces', '--config-per-case'],
        OUT / 'semantic_worker.log')
    ready(OUT / 'runs/semantic_worker_0_ready.json', semantics, 300)
    case = OUT / 'runs/kitchen20_12'
    process = start('running_single_continuous_case', native(ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v21/run_sim62.py',
        ['--output', case], 'cpu'), case / 'isaac.log')
    code = process.wait()
    if not (case / 'result.json').exists():
        raise RuntimeError(f'Navigation infrastructure failed, exit {code}; no retry')
    result = json.loads((case / 'result.json').read_text())
    state.update(status='complete', outcome=result['outcome'], frames=result['frames'],
                 sim_seconds=result['sim_seconds'], semantic_calls=result['semantic_calls'],
                 navigation_returncode=code, finished_utc=datetime.now(timezone.utc).isoformat())
    save()
finally:
    # Stop only these services, after our single native client has exited.
    (OUT / 'runs/STOP_SEMANTICS').touch()
    if (OUT / 'shared_renderer').exists():
        (OUT / 'shared_renderer/STOP').touch()
    for proc in reversed(owned):
        try:
            proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=15)
    for log in logs:
        log.close()
