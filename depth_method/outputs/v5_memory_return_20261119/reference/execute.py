"""Single simulated board → sink → board transfer using exactly the prepared v5 sources."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
TRIAL = OUT / 'trial'
CASE = TRIAL / 'runs/kitchen20_12'
RENDER = OUT / 'renderer'
ENTRY = OUT / 'navigation.py'
COMPAT = ROOT / 'depth_method/compat/isaaclab3_sim62'
TEMPLATE = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/camera_bootstrap.json'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
PYTHON = ROOT / 'our_method/.venv/bin/python'
SERVICES = []


def start(args, log):
    with (OUT / log).open('x') as stream:
        return subprocess.Popen(args, cwd=ROOT, env=ENV, stdout=stream, stderr=subprocess.STDOUT)


def container(script, *args, device='cpu'):
    kit = '--/renderer/activeGpu=3 --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false'
    command = ['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python', script, *args, '--device', device, '--kit_args='+kit]
    return ['docker','exec','--user','ubuntu','-e','CUDA_VISIBLE_DEVICES=3','-e','PYTHONDONTWRITEBYTECODE=1',
            '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','team-gpu7','bash','-c',
            'source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(map(str, command))]


def ready(path, proc, timeout=900):
    began = time.monotonic()
    while not path.exists():
        if proc.poll() is not None or time.monotonic()-began > timeout:
            raise RuntimeError(f'Service did not produce {path} (exit {proc.poll()})')
        time.sleep(.5)


def checked(args, log):
    code = start(args, log).wait()
    if code:
        raise RuntimeError(f'{log} exit {code}')


try:
    for folder in (CASE, TRIAL/'preflight'):
        path=folder/'run_config.json'
        config=json.loads(path.read_text())
        config.update(shared_renderer=str(RENDER),gpu=3)
        path.write_text(json.dumps(config,indent=2)+'\n')
    renderer=start(container(COMPAT/'renderer_service.py','--output',RENDER,'--scene',TRIAL/'scene_input.usda',
                             '--camera-template',TEMPLATE,'--backend','isaacsim_rtx','--audit-body-poses',device='cuda:0'),
                   'renderer.log')
    SERVICES.append((renderer,RENDER/'STOP'))
    worker=start([PYTHON,TRIAL/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py','--round',TRIAL/'runs','--gpu','3','--context-surfaces','--config-per-case'],'worker.log')
    SERVICES.append((worker,TRIAL/'runs/STOP_SEMANTICS'))
    ready(RENDER/'ready.json',renderer)
    ready(TRIAL/'runs/semantic_worker_0_ready.json',worker)
    checked(container(ENTRY,'--output',TRIAL/'preflight'),'preflight.log')
    assert json.loads((TRIAL/'preflight/native_preflight.json').read_text())['passed']
    checked(container(ENTRY,'--output',CASE),'navigation.log')
    result=json.loads((CASE/'result.json').read_text())
    print(json.dumps({k:result.get(k) for k in ('navigation_version','outcome','sim_seconds','frames','contacts')}))
finally:
    for proc, stop in SERVICES:
        if proc.poll() is None and stop.parent.exists():
            stop.touch()
    for proc, stop in SERVICES:
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.terminate()
