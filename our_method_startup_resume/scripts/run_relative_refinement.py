"""Prepare and execute a frozen 3-state / 4-controller development comparison."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from rgbnav.evaluation import sha256

ROOT = Path(__file__).resolve().parents[1]
MODES = ['r16_stop', 'scan_servo', 'visual_servo', 'visual_mpc']


def write(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT/'config/method_r16_final.json').read_text())
    config['execution'].update(linear_speed_m_s=.10, angular_speed_rad_s=.60, allow_backward=True)
    write(folder/'config.json', config)
    original = ROOT/'outputs/test_v76_r16_three_stage_10_20261024'
    prior = json.loads((original/'manifest.json').read_text())
    cases = []
    for number in [9, 20, 47]:
        key = f'task_{number:06d}_a00'
        case = copy.deepcopy(next(c for c in prior['cases'] if c['id'] == key))
        episode = original/'episodes'/key
        state = np.load(episode/'trajectory.npz')['states'][-1].copy()
        if np.linalg.norm(state[9:12]) >= .02 or abs(state[14]) >= .05:
            raise ValueError('Archived handoff is moving')
        state[:2] = 0.
        state[9:15] = 0.
        state[17:21] = 0.
        case.update(initial_state=state.tolist(), handoff_source=str(episode),
            handoff_observations_sha256=sha256(episode/'observations.jsonl'),
            handoff_kind='archived_actual_R16_stopped_state')
        cases.append(case)
    protocol = dict(variants=MODES, duration_s=30., braking_recording_extra_s=1.,
        strict_position_m=.08, strict_heading_rad=.12, fine_position_m=.03, fine_heading_rad=.05,
        online_position_m=.025, online_heading_rad=.045, settle_s=.6,
        baseline='Hold the archived actual R16 stop; no whole-navigation rerun',
        split='Previously developed test cases; not a new holdout',
        teaching='Three offline RGB/scans at station and nominal 10cm/18cm backward offsets; scan registration supplies all metric teaching transforms',
        additional_information='All four modes receive the same measured multi-view reference; this was unavailable to original R16',
        visual='SIFT + scan-scaled triangulation + robust planar reprojection, quality gates, fixed 0.8 visual correction, scan fallback',
        mpc='6s bounded nonlinear shooting; 30Hz actuator ramp; full-plan sampled footprint gate and shared exact executed-prefix lease/braking gate',
        safety='Original R16 footprint/unknown-space/margin/braking rules, taught scan prior plus live scans; full navigation history map not restored',
        scan_rng='Same sensor seed reset for every controller at each paired initial state',
        time_mode='Physics pauses during synchronous inference; no wall-clock real-time claim',
        policy_uses_world_pose=False, numeric_goal_pose_sent=False, train_steps=0, automatic_retries=0)
    manifest = copy.deepcopy(prior)
    manifest.update(cases=cases, adapter_config=config, purpose='relative_pose_servo_mpc_development_pilot', relative_protocol=protocol)
    write(folder/'manifest.json', manifest)
    write(folder/'protocol.json', protocol)
    frozen = {}
    snapshot = folder/'source_snapshot'
    for subfolder in ['rgbnav', 'config']:
        for source in (ROOT/subfolder).glob('*.py' if subfolder == 'rgbnav' else '*.json'):
            target = snapshot/subfolder/source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            frozen[str(source)] = sha256(source)
    for source in (ROOT/'scripts').glob('*relative_refinement*.py'):
        target = snapshot/'scripts'/source.name
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(source.read_bytes())
        frozen[str(source)] = sha256(source)
    for source in [ROOT.parent/'wam_nav/wamnav/isaac_runtime.py', ROOT.parent/'wam_nav/wamnav/client.py',
                   ROOT.parent/'wam_nav/scripts/run_render_benchmark.py']:
        frozen[str(source)] = sha256(source)
    write(folder/'frozen_sources.json', frozen)
    verified = []
    for name, digest in prior['evaluation_source_sha256'].items():
        source = ROOT/name
        if sha256(source) != digest:
            raise ValueError(f'Original R16 source has changed: {source}')
        verified.append(name)
    write(folder/'original_R16_validation.json', dict(unchanged=True, files=verified))


def execute(folder, policy_port=19860, kit_port=8960):
    env = dict(os.environ, PYTHONPATH=str(ROOT)+':'+str(ROOT.parent/'wam_nav'),
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    owned, began = [], time.monotonic()
    def start(name, command):
        log = (folder/(name+'.log')).open('w')
        process = subprocess.Popen(command, cwd='/tmp', env=env, stdout=log,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        owned.append((process, log))
        write(folder/(name+'_launch.json'), dict(pid=process.pid, command=command))
        return process
    try:
        service = start('service', [sys.executable, str(ROOT/'scripts/serve_relative_refinement.py'),
            '--folder', str(folder), '--port', str(policy_port)])
        while not (folder/'service_ready.json').exists():
            if service.poll() is not None or time.monotonic()-began > 30:
                raise RuntimeError('Service startup failed')
            time.sleep(.2)
        tunnel = start('tunnel', ['ssh', '-N', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes',
            '-R', f'127.0.0.1:{policy_port}:127.0.0.1:{policy_port}', 'fyp'])
        time.sleep(1)
        if tunnel.poll() is not None:
            raise RuntimeError('RPC tunnel failed')
        workers = []
        for index in range(3):
            workers.append(start(f'kit_{index}', ['docker', 'exec', '-u', 'ubuntu', 'team-gpu7',
                '/tmp/kitchen-nav-tools/bin/python', str(ROOT.resolve()/'scripts/run_relative_refinement_kit.py'),
                '--folder', str(folder.resolve()), '--case-index', str(index), '--gpu', str(index+4),
                '--port', str(kit_port+index), '--policy-port', str(policy_port)]))
        while any(worker.poll() is None for worker in workers):
            if any(process.poll() is not None for process in [service, tunnel]) or any(
                    worker.poll() not in (None, 0) for worker in workers):
                raise RuntimeError('Station refinement process failed; see owned logs')
            if time.monotonic()-began > 3600:
                raise TimeoutError('Paired refinement bound exceeded')
            write(folder/'pipeline_status.json', dict(phase='evaluating', wall_s=time.monotonic()-began))
            time.sleep(3)
        if any(worker.returncode != 0 for worker in workers):
            raise RuntimeError('Station refinement worker failed')
        for source, digest in json.loads((folder/'frozen_sources.json').read_text()).items():
            if sha256(Path(source)) != digest:
                raise ValueError(f'Frozen source changed: {source}')
        results = [json.loads((folder/f'eval_{index}/result.json').read_text()) for index in range(3)]
        write(folder/'result.json', dict(status='completed', cases=results,
            source_hashes_unchanged=True, wall_s=time.monotonic()-began))
        write(folder/'pipeline_status.json', dict(phase='completed', wall_s=time.monotonic()-began))
    except BaseException:
        write(folder/'pipeline_error.json', dict(traceback=traceback.format_exc()))
        raise
    finally:
        sys.path.insert(0, str(ROOT.parent/'wam_nav/scripts'))
        from run_test3 import stop_actor
        for index in range(3):
            launch = folder/f'eval_{index}/kit/launch.json'
            if launch.exists():
                stop_actor(json.loads(launch.read_text()), kit_port+index)
        for process, _ in owned:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process, log in owned:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=20)
            log.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    folder = args.output.resolve()
    prepare(folder)
    if not args.prepare_only:
        execute(folder)
