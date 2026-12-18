"""Frozen v1/recovery comparison; include failure progress in acceptance."""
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
    parent = ROOT/'outputs/staged_parking_mpc_20261026_v1'
    manifest = copy.deepcopy(json.loads((parent/'manifest.json').read_text()))
    cases, assets = [], {}
    for number in [47, 9, 20, 58, 63, 96]:
        original = next(c for c in manifest['cases'] if c['id'] == f'task_{number:06d}_a00')
        index = manifest['cases'].index(original)
        case = copy.deepcopy(original)
        handoff = folder/f'handoff_{len(cases)}.npz'
        shutil.copy2(case['handoff_arrays'], handoff)
        case.update(handoff_arrays=str(handoff), frozen_v1_comparison=str(parent/f'eval_{index}/staged_mpc'),
                    prior_free_mpc_comparison=str(parent/f'eval_{index}/restored_mpc'))
        ref = Path(case['station_reference_source'])
        for asset in [handoff, ref/'scans.npz', *sorted((ref/'rgb').glob('*.png'))]:
            assets[str(asset)] = sha256(asset)
        cases.append(case)
    protocol = copy.deepcopy(manifest['handoff_protocol'])
    protocol.update(variants=['recoverable_mpc', 'staged_mpc'],
        purpose='Restore microwave progress without regressing the five successful staged paths',
        stages='Frozen v1 tracking unchanged when its point path is safe; otherwise a declared '
               '2cm stopping set, zero/one-cusp full route and bounded stopped observation prefixes.',
        recovery='At most three recovery planning episodes, three short observation prefixes, '
                 'two gear changes, 22s elapsed and 0.8m estimated cumulative motion; stop before replanning.',
        arrival_reference='Scoring and online arrival remain the original taught station zero; '
                          'alternate planning endpoints lie within 0.02m with unchanged heading zero.',
        split='Same six previously observed development states; no untouched holdout or full-navigation claim.',
        input_assets_sha256=assets,
        acceptance=dict(no_collisions=True, preserve_all_five_successful_cases=True,
            successful_case_duration_increase_limit_s=.5,
            successful_case_path_increase_limit_m=.01,
            successful_case_reversals_increase_limit=0,
            microwave_final_position_not_worse_than_prior_free_mpc_plus_m=.002,
            microwave_best_position_not_worse_than_prior_free_mpc_plus_m=.002,
            microwave_recovery_duration_limit_s=22., microwave_path_limit_m=.8,
            microwave_reversals_limit=2, microwave_max_goal_distance_limit_m=.35,
            unchanged_fine_position_m=.03, unchanged_fine_heading_rad=.05),
        aspirational_goal='Fine success 6/6; report this separately from partial-progress regression gates.')
    manifest.update(cases=cases, handoff_protocol=protocol, purpose='recoverable_staged_parking_development_v2')
    write(folder/'manifest.json', manifest); write(folder/'protocol.json', protocol)
    write(folder/'config.json', manifest['adapter_config'])
    parents = json.loads((parent/'frozen_sources.json').read_text())
    for path, digest in parents.items():
        if sha256(Path(path)) != digest:
            raise ValueError('Frozen v1 source changed: '+path)
    write(folder/'parent_sources_verified.json', parents)
    sources = [*(ROOT/'rgbnav').glob('*.py'), *(ROOT/'scripts').glob('serve_*.py'),
        ROOT/'scripts/run_recoverable_parking.py', ROOT/'scripts/run_slam_handoff_kit.py',
        ROOT/'tests/test_recoverable_parking.py', ROOT.parent/'wam_nav/wamnav/isaac_runtime.py',
        ROOT.parent/'wam_nav/wamnav/client.py']
    frozen = {}
    for source in sources:
        destination = folder/'source_snapshot'/source.relative_to(ROOT.parent)
        destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, destination)
        frozen[str(source)] = sha256(source)
    write(folder/'frozen_sources.json', frozen)
    for name, expected in manifest['evaluation_source_sha256'].items():
        if sha256(ROOT/name) != expected:
            raise ValueError('Original R16 source changed: '+name)
    write(folder/'original_R16_validation.json', dict(unchanged=True,
        hashes=manifest['evaluation_source_sha256']))


def execute(folder, policy_port=19920, kit_port=9050):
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
        service = start('service', [sys.executable, str(ROOT/'scripts/serve_recoverable_parking.py'),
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
                    raise RuntimeError('Paired recovery process failed; see owned logs')
                if time.monotonic()-began > 3600:
                    raise TimeoutError('Recovery comparison bound exceeded')
                write(folder/'pipeline_status.json', dict(phase='evaluating', batch=list(batch),
                                                          wall_s=time.monotonic()-began))
                time.sleep(3)
        for source, expected in json.loads((folder/'frozen_sources.json').read_text()).items():
            if sha256(Path(source)) != expected:
                raise ValueError('Frozen source changed: '+source)
        cases = [json.loads((folder/f'eval_{i}/result.json').read_text()) for i in range(6)]
        write(folder/'result.json', dict(status='completed', cases=cases,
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
