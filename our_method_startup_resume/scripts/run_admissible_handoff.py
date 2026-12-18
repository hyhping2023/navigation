"""Fixed follow-up: point-target versus admitted stopping-set MPC."""
import argparse,json,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
from rgbnav.evaluation import sha256
from scripts.run_slam_handoff import prepare as prepare_previous,write
ROOT=Path(__file__).resolve().parents[1]


def prepare(folder):
    prepare_previous(folder)
    manifest=json.loads((folder/'manifest.json').read_text());protocol=manifest['handoff_protocol']
    protocol.update(variants=['restored_mpc','region_mpc'],stages='Point target vs admitted stopping set; same v2 handoff/MPC',
        stopping_set='15 fixed SE2 poses of radius <=0.020m and yaw=0, strictly inside unchanged online 0.025m/0.045rad verifier; choose admitted minimum displacement and latch until unsafe',
        recovery='Disabled in both comparison arms',
        motivation='Post-hoc v2 microwave map replay rejects exact reference but admits 2cm backward pose inside the original tolerance; new hypothesis, old results untouched',
        checkpoint_selection='No training; both algorithms frozen before this whole six-trial comparison',
        additional_physical_trials=6,previous_executions_are_development_evidence=True)
    manifest['purpose']='admitted_stopping_set_development_v3'
    write(folder/'manifest.json',manifest);write(folder/'protocol.json',protocol)
    frozen=json.loads((folder/'frozen_sources.json').read_text())
    for name in ['run_admissible_handoff.py','serve_admissible_handoff.py']:
        source=ROOT/'scripts'/name;shutil.copy2(source,folder/'source_snapshot/scripts'/name);frozen[str(source)]=sha256(source)
    target=folder/'source_snapshot/tests/test_admissible_terminal.py';shutil.copy2(ROOT/'tests/test_admissible_terminal.py',target)
    write(folder/'frozen_sources.json',frozen)


def execute(folder, policy_port=19880, kit_port=8990):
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
