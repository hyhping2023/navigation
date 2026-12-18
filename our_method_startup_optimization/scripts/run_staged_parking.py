"""Freeze a paired parking-control comparison on six archived R16 states."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from rgbnav.evaluation import sha256
from scripts.run_relative_refinement import write

ROOT = Path(__file__).resolve().parents[1]


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=False)
    sources = [ROOT/'outputs/slam_handoff_mpc_recovery_20261026_v2_run2',
               ROOT/'outputs/refinement_transfer_20261026_v3_run2']
    parent = json.loads((sources[0]/'manifest.json').read_text())
    manifest, cases, assets = copy.deepcopy(parent), [], {}
    for source in sources:
        previous = json.loads((source/'manifest.json').read_text())
        for index, original in enumerate(previous['cases']):
            case = copy.deepcopy(original)
            handoff = folder/f'handoff_{len(cases)}.npz'
            shutil.copy2(case['handoff_arrays'], handoff)
            reference = Path(case.get('station_reference_source', source/f'eval_{index}/station_reference'))
            case.update(handoff_arrays=str(handoff), station_reference_source=str(reference),
                        comparison_source=str(source/f'eval_{index}/restored_mpc'))
            for asset in [handoff, reference/'scans.npz', *sorted((reference/'rgb').glob('*.png'))]:
                assets[str(asset)] = sha256(asset)
            cases.append(case)
    protocol = copy.deepcopy(parent['handoff_protocol'])
    protocol.update(variants=['staged_mpc', 'restored_mpc'],
        purpose='Committed parking path and stage-constrained tracking MPC',
        stages='Fixed zero/one-cusp turn-drive-turn paths; stop at all primitive boundaries; '
               '8 x 0.1 s time-referenced nonlinear tracking MPC; no free gear changes',
        recovery='Disabled in both arms. No complete checked parking path => explicit safe stop.',
        split='Six previously observed development states; includes former transfer cases. '
              'Not a new holdout and not an end-to-end navigation test.',
        previous_pilot='Identical archived states, full SLAM handoffs, cached measured station '
                       'references, paired C1 RNG and unchanged physics/scoring for both arms.',
        mpc='Baseline unchanged; proposed tracker uses an actual-time reference, gear-specific '
            'bounds and dense 30 Hz prediction plus braking; original lease gate retained.',
        information_difference='Identical measured sensor/reference/map payloads in both arms.',
        input_assets_sha256=assets,
        acceptance=dict(no_collisions=True, fine_success_count_not_lower_than_baseline=True,
            compare_efficiency_only_on_paired_successes=True,
            successful_trial_duration_limit_s=10., successful_trial_direction_changes_limit=2,
            successful_trial_path_length_limit_m=.35,
            paired_success_mean_time_reduction_min=.30,
            paired_success_mean_path_reduction_min=.30,
            unchanged_fine_position_m=.03, unchanged_fine_heading_rad=.05),
        motion_metric_definition='Physical 120Hz XY path length; requested |v|>0.01 m/s '
                                'for >=0.2s for a significant signed motion segment.')
    manifest.update(cases=cases, purpose='committed_staged_parking_development_v1',
                    handoff_protocol=protocol)
    write(folder/'manifest.json', manifest); write(folder/'protocol.json', protocol)
    write(folder/'config.json', manifest['adapter_config'])
    # Freeze the baseline parent and every runtime dependency before any rollout.
    prior_sources = json.loads((sources[1]/'frozen_sources.json').read_text())
    for name, expected in prior_sources.items():
        if sha256(Path(name)) != expected:
            raise ValueError('Previously frozen source changed: '+name)
    write(folder/'parent_sources_verified.json', prior_sources)
    frozen = {}
    for source in [*(ROOT/'rgbnav').glob('*.py'),
                   *(ROOT/'scripts').glob('serve_*handoff.py'),
                   ROOT/'scripts/serve_staged_parking.py', ROOT/'scripts/run_staged_parking.py',
                   ROOT/'scripts/serve_relative_refinement.py', ROOT/'tests/test_staged_parking.py',
                   ROOT/'scripts/run_slam_handoff_kit.py',
                   ROOT.parent/'wam_nav/wamnav/isaac_runtime.py',
                   ROOT.parent/'wam_nav/wamnav/client.py']:
        dest = folder/'source_snapshot'/source.relative_to(ROOT.parent)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, dest)
        frozen[str(source)] = sha256(source)
    for name, expected in parent['evaluation_source_sha256'].items():
        if sha256(ROOT/name) != expected:
            raise ValueError('Original R16 evaluation source changed: '+name)
    write(folder/'frozen_sources.json', frozen)
    write(folder/'original_R16_validation.json', dict(unchanged=True,
          hashes=parent['evaluation_source_sha256']))


def execute(folder, policy_port=19900, kit_port=9030):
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
        service = start('service', [sys.executable, str(ROOT/'scripts/serve_staged_parking.py'),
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
        # Three simulators at a time; one paired comparison per archived state.
        for batch in [range(3), range(3, 6)]:
            workers = []
            for index in batch:
                workers.append(start(f'kit_{index}', ['docker', 'exec', '-u', 'ubuntu', 'team-gpu7',
                    '/tmp/kitchen-nav-tools/bin/python', str(ROOT/'scripts/run_slam_handoff_kit.py'),
                    '--folder', str(folder), '--case-index', str(index), '--gpu', str(index%3),
                    '--port', str(kit_port+index), '--policy-port', str(policy_port)]))
            while any(worker.poll() is None for worker in workers):
                if any(p.poll() is not None for p in [service, tunnel]) or any(
                        w.poll() not in (None, 0) for w in workers):
                    raise RuntimeError('Paired simulator process failed; see owned logs')
                if time.monotonic()-began > 3600:
                    raise TimeoutError('Parking comparison bound exceeded')
                write(folder/'pipeline_status.json', dict(phase='evaluating', batch=list(batch),
                                                          wall_s=time.monotonic()-began))
                time.sleep(3)
        for source, expected in json.loads((folder/'frozen_sources.json').read_text()).items():
            if sha256(Path(source)) != expected:
                raise ValueError('Frozen source changed: '+source)
        results = [json.loads((folder/f'eval_{i}/result.json').read_text()) for i in range(6)]
        write(folder/'result.json', dict(status='completed', cases=results,
              source_hashes_unchanged=True, wall_s=time.monotonic()-began))
        write(folder/'pipeline_status.json', dict(phase='completed', wall_s=time.monotonic()-began))
    except BaseException:
        write(folder/'pipeline_error.json', dict(traceback=traceback.format_exc())); raise
    finally:
        sys.path.insert(0, str(ROOT.parent/'wam_nav/scripts'))
        from run_test3 import stop_actor
        for index in range(6):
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
                os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=20)
            log.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--execute-only', action='store_true')
    args = parser.parse_args(); folder = args.output.resolve()
    if args.execute_only:
        execute(folder)
    else:
        prepare(folder)
        if not args.prepare_only:
            command = [sys.executable, str(Path(__file__).resolve()), '--output', str(folder), '--execute-only']
            with (folder/'supervisor.log').open('w') as log:
                process = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ,
                    PYTHONPATH=str(ROOT)+':'+str(ROOT.parent/'wam_nav')), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            write(folder/'supervisor_launch.json', dict(pid=process.pid, command=command))
            print(json.dumps(dict(pid=process.pid, folder=str(folder))))
