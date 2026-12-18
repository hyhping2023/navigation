"""Execute the registered chain against the guarded fridge offset experiment."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from run_sim62_three import CHAIN, FRIDGE_PROMPT, POLICY_VARIANT

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v38-guarded-offset'
COMPAT = ROOT / 'depth_method/compat/isaaclab3_sim62'
DESTINATION = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_guarded_offset_20261118_v1'
CASE = DESTINATION / 'runs/kitchen20_12'
RENDERER = OUTPUT / 'renderer'
SEMANTICS = OUTPUT / 'semantic_round'
GATE = OUTPUT / 'engineering_01/engineering_gate.json'
CAMERA = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/camera_bootstrap.json'
PYTHON = ROOT / 'our_method/.venv/bin/python'
SIM_PYTHON = '/home/ubuntu/envs/isaaclab3-sim6.2/bin/python'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
OWNED = []
state = dict(case=str(CASE.relative_to(ROOT)), renderer_gpu=4, semantic_gpu=5, navigation_launches=0)


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def phase(status, **details):
    state.update(status=status, **details)
    write(OUTPUT / 'status.json', state)
    print(json.dumps(state), flush=True)


def container(*command):
    return ['docker', 'exec', '--user', 'ubuntu', '-e', 'CUDA_VISIBLE_DEVICES=4',
            '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'OPENBLAS_NUM_THREADS=1',
            '-e', 'OMP_NUM_THREADS=1', 'team-gpu7', 'bash', '-c',
            'source /home/ubuntu/isaaclab3-sim62.env\nexec ' + shlex.join(map(str, command))]


def native(script, *arguments, device='cpu'):
    kit = ('--/renderer/activeGpu=4 --/renderer/multiGpu/enabled=false '
           '--/plugins/carb.tasking.plugin/threadCount=8 '
           '--/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false')
    return container(SIM_PYTHON, script, *arguments, '--device', device, '--kit_args=' + kit)


def run(command, log):
    with log.open('x') as stream:
        subprocess.run(command, cwd=ROOT, env=ENV, stdout=stream, stderr=subprocess.STDOUT, check=True)


def start(command, log, stop_path=None):
    with log.open('x') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=ENV, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    OWNED.append((process, stop_path))
    return process


def ready(path, process, timeout):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if process.poll() is not None:
            raise RuntimeError(f'Owned process exited before writing {path}: {process.returncode}')
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(0.5)


def main():
    phase('prepare')
    run([PYTHON, CANDIDATE / 'run.py', '--mode', 'prepare', '--output', DESTINATION,
         '--case-id', 'kitchen20_12', '--gate-receipt', GATE], OUTPUT / 'prepare.log')
    run(container(SIM_PYTHON, COMPAT / 'scene_adapter.py', '--root', ROOT,
                  '--output', DESTINATION), OUTPUT / 'scene.log')
    for path in [CASE / 'run_config.json', DESTINATION / 'preflight/run_config.json']:
        job = json.loads(path.read_text())
        job.update(gpu=4, shared_renderer=str(RENDERER), continuous_trial=CHAIN,
                   fridge_prompt_override=FRIDGE_PROMPT,
                   policy_variant=POLICY_VARIANT,
                   renderer_process_ownership='owned RTX; one continuous native PhysX session')
        write(path, job)
    plan_path = DESTINATION / 'experiment_plan.json'
    plan = json.loads(plan_path.read_text())
    plan.update(continuous_trial=CHAIN, acceptance_basis='practical_success',
                policy_variant=POLICY_VARIANT,
                semantic_prompt_override={'fridge': [FRIDGE_PROMPT]})
    write(plan_path, plan)
    run([PYTHON, OUTPUT / 'run_sim62_three.py', '--check-output', CASE],
        OUTPUT / 'dispatch_admission.log')
    SEMANTICS.mkdir()
    (SEMANTICS / 'case12').symlink_to(CASE, target_is_directory=True)

    phase('starting_renderer')
    renderer = start(native(COMPAT / 'renderer_service.py', '--output', RENDERER,
                            '--scene', DESTINATION / 'scene_input.usda', '--camera-template', CAMERA,
                            '--backend', 'isaacsim_rtx', '--audit-body-poses', device='cuda:0'),
                     OUTPUT / 'renderer.log', RENDERER / 'STOP')
    ready(RENDERER / 'ready.json', renderer, 900)
    phase('native_preflight')
    run(native(OUTPUT / 'run_sim62_three.py', '--output', DESTINATION / 'preflight'),
        OUTPUT / 'preflight.log')
    assert json.loads((DESTINATION / 'preflight/native_preflight.json').read_text())['passed']

    phase('starting_semantic_worker')
    model = DESTINATION / 'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'
    worker = start([PYTHON, model, '--round', SEMANTICS, '--gpu', '5', '--context-surfaces',
                    '--config-per-case'], OUTPUT / 'semantics.log', SEMANTICS / 'STOP_SEMANTICS')
    ready(SEMANTICS / 'semantic_worker_0_ready.json', worker, 300)
    phase('navigation', navigation_launches=1, wall_start_epoch=time.time())
    simulation = start(native(OUTPUT / 'run_sim62_three.py', '--output', CASE), CASE / 'isaac.log')
    code = simulation.wait()
    result = json.loads((CASE / 'result.json').read_text())
    phase('result_written', process_returncode=code, wall_end_epoch=time.time(),
          outcome=result['outcome'], sim_seconds=result['sim_seconds'], frames=result['frames'],
          semantic_calls=result['semantic_calls'], contacts=len(result['contacts']))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        phase('failed', error=repr(error))
        raise
    finally:
        for process, stop in OWNED:
            if stop is not None and process.poll() is None and stop.parent.exists():
                stop.touch()
        for process, _ in reversed(OWNED):
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)
        phase(state['status'], owned_launchers_exited=all(p.poll() is not None for p, _ in OWNED))
