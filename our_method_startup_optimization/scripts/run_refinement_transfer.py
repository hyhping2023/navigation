"""Frozen transfer check on three other archived R16 terminal states."""
import argparse,copy,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from rgbnav.evaluation import sha256
from rgbnav.slam_handoff import pack_archive
from scripts.run_relative_refinement import write
ROOT=Path(__file__).resolve().parents[1]


def prepare(folder):
    folder.mkdir(parents=True,exist_ok=False)
    prior=ROOT/'outputs/test_v76_r16_three_stage_10_20261024'
    v3=ROOT/'outputs/admissible_stopping_set_20261026_v3'
    original=json.loads((prior/'manifest.json').read_text());manifest=copy.deepcopy(original)
    config=json.loads((v3/'config.json').read_text());protocol=copy.deepcopy(json.loads((v3/'protocol.json').read_text()))
    cases=[];assets={}
    for number in [58,63,96]:
        case=copy.deepcopy(next(c for c in original['cases'] if c['id']==f'task_{number:06d}_a00'))
        original_index=next(i for i,c in enumerate(original['cases']) if c['id']==case['id'])
        episode=prior/'episodes'/case['id'];state=np.load(episode/'trajectory.npz')['states'][-1].copy()
        if np.linalg.norm(state[9:12])>=.02 or abs(state[14])>=.05:raise ValueError('Unsettled transfer handoff')
        state[:2]=0.;state[9:15]=0.;state[17:21]=0.
        archive=folder/f'handoff_{len(cases)}.npz';np.savez_compressed(archive,**pack_archive(prior/'policy_outputs'/f'episode_{original_index+1:03d}_{case["task"]["target"]["name"]}'))
        case.update(initial_state=state.tolist(),handoff_arrays=str(archive),handoff_source=str(episode),handoff_kind='archived_R16_terminal_not_used_for_current_refinement_tuning')
        assets[str(archive)]=sha256(archive);assets[str(episode/'trajectory.npz')]=sha256(episode/'trajectory.npz');cases.append(case)
    protocol.update(cases=[c['id'] for c in cases],split='Three other original R16 development cases; new to current terminal-controller tuning, same kitchen and not a globally untouched holdout',
        case_selection='Fixed task IDs 058/063/096 before any of these terminal rollouts; nontrivial archived settled R16 states',
        teaching='Same fixed offline teaching at requested station plus 10cm/18cm backward views; measured C1 supplies scale; all policy arms share references',
        motivation='Transfer validation after fixed v3 stopping-set hypothesis; no parameter changes permitted after observing these results',
        input_assets_sha256=assets)
    manifest.update(cases=cases,adapter_config=config,purpose='frozen_refinement_transfer_same_kitchen',handoff_protocol=protocol)
    write(folder/'manifest.json',manifest);write(folder/'protocol.json',protocol);write(folder/'config.json',config)
    snapshot=folder/'source_snapshot';frozen={}
    # Preserve the exact v3 controller source hashes as an explicit parent.
    parent=json.loads((v3/'frozen_sources.json').read_text())
    for source,digest in parent.items():
        if sha256(Path(source))!=digest:raise ValueError('Parent v3 source changed: '+source)
    write(folder/'parent_v3_sources.json',parent)
    for source in (ROOT/'rgbnav').glob('*.py'):
        dest=snapshot/'rgbnav'/source.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);frozen[str(source)]=sha256(source)
    for name in ['run_refinement_transfer.py','run_refinement_transfer_kit.py','serve_admissible_handoff.py','serve_slam_handoff.py']:
        source=ROOT/'scripts'/name;dest=snapshot/'scripts'/name;dest.parent.mkdir(exist_ok=True);shutil.copy2(source,dest);frozen[str(source)]=sha256(source)
    for source in [ROOT.parent/'wam_nav/wamnav/isaac_runtime.py',ROOT.parent/'wam_nav/wamnav/client.py']:
        frozen[str(source)]=sha256(source)
    for name,digest in original['evaluation_source_sha256'].items():
        if sha256(ROOT/name)!=digest:raise ValueError('R16 source changed')
    write(folder/'original_R16_validation.json',dict(unchanged=True,files=list(original['evaluation_source_sha256'])))
    write(folder/'frozen_sources.json',frozen)


def execute(folder, policy_port=19890, kit_port=9010):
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
        service = start('service', [sys.executable, str(ROOT/'scripts/serve_admissible_handoff.py'),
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
                '/tmp/kitchen-nav-tools/bin/python', str(ROOT.resolve()/'scripts/run_refinement_transfer_kit.py'),
                '--folder', str(folder.resolve()), '--case-index', str(index), '--gpu', str(index),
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
