"""Freeze and own the complete SLAM handoff / terminal-controller comparison."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from rgbnav.evaluation import sha256
from scripts.run_relative_refinement import prepare as prepare_baseline, write
from scripts.serve_slam_handoff import MODES

ROOT = Path(__file__).resolve().parents[1]


def prepare(folder):
    prepare_baseline(folder)
    previous = ROOT/'outputs/relative_pose_servo_mpc_20261026_v1'
    diagnosis = ROOT/'outputs/slam_handoff_diagnosis_20261026_v2'
    manifest = json.loads((folder/'manifest.json').read_text())
    assets = {}
    for index, case in enumerate(manifest['cases']):
        handoff = folder/f'handoff_{index}.npz'
        shutil.copy2(diagnosis/f'handoff_{index}.npz', handoff)
        reference = previous/f'eval_{index}/station_reference'
        case.update(handoff_arrays=str(handoff), station_reference_source=str(reference))
        for source in [handoff, reference/'scans.npz', *sorted((reference/'rgb').glob('*.png'))]:
            assets[str(source)] = sha256(source)
        arrays = dict(np.load(handoff))
        arrays.update(teaching_rgb=np.zeros((3,480,640,3),np.uint8),teaching_ranges_m=np.zeros((3,500),np.float32))
        stream = io.BytesIO();np.savez(stream, **arrays)
        if len(stream.getvalue()) > 15*1024**2:
            raise ValueError('Handoff exceeds bounded RPC packet')
    protocol = dict(variants=MODES, duration_s=30., braking_recording_extra_s=1.,
        strict_position_m=.08, strict_heading_rad=.12, fine_position_m=.03, fine_heading_rad=.05,
        online_position_m=.025, online_heading_rad=.045, settle_s=.6,
        stages='legacy scan servo; complete map/ray handoff servo; repaired MPC; pre-docking recovery; add vision',
        map_handoff='Preserve full grid in original SLAM frame and five seconds of raw-ray history with measured pose quality; no raster rotation or obstacle clearing',
        registration='Map-from-station computed from two estimates of the same handoff base; no world pose or numeric goal enters RPC',
        mpc='Actual-time rebinning of 0.6s knots; signed-distance obstacle objective; dense 30Hz whole-plan and braking query; unchanged command-lease safety',
        recovery='At most two complete, checked hybrid-search routes to observed-free pre-docking poses; bidirectional tracking; 15s per route within unchanged 30s trial cap',
        capture='Distance <=0.75m and heading <=0.85rad; recovery search additionally bounded to 0.75m/0.80rad',
        previous_pilot='Same three archived initial states, taught RGB/scans and paired sensor RNG; repeat legacy servo as physical control',
        split='Old development cases only; no new holdout or whole-navigation claim',
        information_difference='All arms receive same controller-owned handoff and taught-reference payload; legacy arm deliberately ignores handoff',
        safety='Original R16 footprint, 0.07375m effective margin, unknown-space and all early-braking checks; single C1 scan plane',
        timing='Synchronous inference pauses simulation; no hardware real-time claim',
        no_world_pose_in_policy=True, numeric_goal_pose_sent=False, train_steps=0, automatic_retries=0,
        end_to_end_gate='Before full-navigation evaluation, require safety checks and no unresolved handoff/controller infrastructure errors; report whether new-case evaluation is admitted',
        input_assets_sha256=assets)
    manifest.update(purpose='slam_handoff_mpc_recovery_development_v2', handoff_protocol=protocol)
    manifest.pop('relative_protocol', None)
    write(folder/'manifest.json', manifest);write(folder/'protocol.json', protocol)
    shutil.copy2(diagnosis/'diagnosis.json', folder/'offline_handoff_diagnosis.json')
    frozen = json.loads((folder/'frozen_sources.json').read_text())
    for name in ['run_slam_handoff.py','serve_slam_handoff.py','run_slam_handoff_kit.py','diagnose_slam_handoff.py']:
        source = ROOT/'scripts'/name
        shutil.copy2(source, folder/'source_snapshot/scripts'/name)
        frozen[str(source)] = sha256(source)
    for source in (ROOT/'tests').glob('test_slam_handoff.py'):
        target=folder/'source_snapshot/tests'/source.name;target.parent.mkdir(exist_ok=True);shutil.copy2(source,target)
    write(folder/'frozen_sources.json', frozen)


def execute(folder, policy_port=19870, kit_port=8970):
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
        service = start('service', [sys.executable, str(ROOT/'scripts/serve_slam_handoff.py'),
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
                '/tmp/kitchen-nav-tools/bin/python', str(ROOT.resolve()/'scripts/run_slam_handoff_kit.py'),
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
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--execute-only',action='store_true')
    args=parser.parse_args();folder=args.output.resolve()
    if args.execute_only:
        execute(folder)
    else:
        prepare(folder)
        if not args.prepare_only:
            env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT.parent/'wam_nav'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            command=[sys.executable,str(Path(__file__).resolve()),'--output',str(folder),'--execute-only']
            with (folder/'supervisor.log').open('w') as log:
                process=subprocess.Popen(command,cwd='/tmp',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(folder/'supervisor_launch.json',dict(pid=process.pid,command=command))
            print(json.dumps(dict(pid=process.pid,folder=str(folder))))
