"""Fixed v36 local repetitions; failure stops this version, never overwrites it."""
from datetime import datetime,timezone
import json,os,shlex,shutil,subprocess,time
from pathlib import Path

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v36';COMPAT=ROOT/'depth_method/compat/isaaclab3_sim62'
GATE=OUT/'engineering_01/engineering_gate.json';PY=ROOT/'our_method/.venv/bin/python'
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
owned=[];streams=[];state=dict(status='waiting_full_engineering',attempts=[],owned_processes=[],
    started_utc=datetime.now(timezone.utc).isoformat(),policy='rgbd-v4-target-centered-dev-v36',
    registered_local_case='kitchen20_03',predeclared_repetitions=3,automatic_same_version_retries=0,
    conditions='Original case03, fixed candidate/config; run2/3 only if run1 controller arrives with no contact')

def read(p):return json.loads(p.read_text())
def write(p,v):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def save():write(OUT/'local_suite_status.json',state)
def start(name,command,log):
    stream=log.open('w');streams.append(stream)
    proc=subprocess.Popen(command,env=ENV,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    owned.append(proc);state['owned_processes'].append(dict(role=name,pid=proc.pid,command=command))
    state['status']=name;save();return proc
def native(script,args):
    cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(script),*map(str,args),'--device','cpu',
        '--kit_args=--/renderer/activeGpu=4 --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false']
    return ['docker','exec','--user','ubuntu','-e','CUDA_VISIBLE_DEVICES=4','-e','PYTHONDONTWRITEBYTECODE=1',
        '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','team-gpu7','bash','-c',
        'source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)]
def ready(path,proc,timeout=900):
    began=time.monotonic()
    while not path.exists():
        if proc.poll() is not None:raise RuntimeError(f'{path} absent, process exit {proc.returncode}')
        if time.monotonic()-began>timeout:raise TimeoutError(str(path))
        time.sleep(.5)
def prepare(index):
    dest=ROOT/f'classroom_scene/evaluations/kitchen20_sim62_sink03_v36_local_20261118_r{index}'
    with (OUT/f'prepare_r{index}.log').open('w') as stream:
        subprocess.run([str(PY),str(C/'run.py'),'--mode','prepare','--output',str(dest),'--case-id','kitchen20_03','--gate-receipt',str(GATE)],
            env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
    cmd=['docker','exec','--user','ubuntu','-e','PYTHONDONTWRITEBYTECODE=1','team-gpu7','bash','-c',
        'source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join([
            '/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(COMPAT/'scene_adapter.py'),'--root',str(ROOT),'--output',str(dest)])]
    with (OUT/f'scene_r{index}.log').open('w') as stream:subprocess.run(cmd,env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
    for name in ('runs/kitchen20_03/run_config.json','preflight/run_config.json'):
        p=dest/name;job=read(p);job.update(gpu=4,shared_renderer=str(OUT/'navigation_renderer'),renderer_process_ownership='owned shared RTX; separate per-run PhysX')
        write(p,job)
    case=dest/'runs/kitchen20_03'
    (OUT/'semantic_round'/f'repetition_{index}').symlink_to(case,target_is_directory=True)
    state['attempts'].append(dict(index=index,output=str(dest.relative_to(ROOT)),case=str(case.relative_to(ROOT)),status='prepared'))
    save();return dest,case
def consume(proc,index,case):
    code=proc.wait();result=case/'result.json'
    if not result.exists():
        state['attempts'][index-1].update(status='infrastructure_failed',returncode=code)
        save();raise RuntimeError(f'Local run {index} has no result, no retry')
    r=read(result);passed=r['outcome']=='arrived_rgbd_confirmed' and not r['contacts']
    state['attempts'][index-1].update(status='controller_arrived' if passed else 'navigation_failed',
        outcome=r['outcome'],frames=r['frames'],sim_seconds=r['sim_seconds'],semantic_calls=r['semantic_calls'],
        returncode=code,contact_count=len(r['contacts']),raw_pass=passed)
    save();return passed

def main():
    global GATE
    save();began=time.monotonic()
    prior_status=OUT.with_name('v4_basin_sim_admission_20261118_v35')/'local_suite_status.json'
    while not read(prior_status).get('owned_processes_exited'):
        if time.monotonic()-began>2700:raise TimeoutError('Prior v35 owned services not finished')
        time.sleep(.5)
    began=time.monotonic()
    gate_paths=[OUT/f'engineering_{i:02d}/engineering_gate.json' for i in (1,)]
    while True:
        passing=[p for p in gate_paths if p.exists() and read(p).get('synchronous_checks_passed')]
        if passing:
            GATE=passing[0];state['engineering_gate']=str(GATE.relative_to(ROOT));save();break
        if all(p.exists() for p in gate_paths):raise RuntimeError('Both unchanged full engineering attempts failed; no native execution')
        if time.monotonic()-began>1800:raise TimeoutError('Engineering gate not completed')
        time.sleep(.5)
    gate=read(GATE)
    assert gate['synchronous_checks_passed'] and gate['all_tests_executed'] and gate['passed']+gate['failed']==gate['total']==2643
    assert read(OUT.with_name('v4_basin_optimization_20261117_v29')/'holdout_validation.json')['passed']
    (OUT/'semantic_round').mkdir(exist_ok=False)
    state['status']='preparing_first_local_run';save();dest,case=prepare(1)
    prior=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1'
    render_args=['--output',OUT/'navigation_renderer','--scene',dest/'scene_input.usda',
        '--camera-template',prior/'camera_bootstrap.json','--backend','isaacsim_rtx','--audit-body-poses']
    renderer_command=native(COMPAT/'renderer_service.py',render_args)
    # Render service needs a CUDA device; navigation physics remains CPU.
    renderer_command[-1]=renderer_command[-1].replace('--device cpu','--device cuda:0')
    render=start('initializing_navigation_RTX',renderer_command,OUT/'navigation_renderer.log')
    ready(OUT/'navigation_renderer/ready.json',render)
    preflight=start('native_preflight',native(C/'run_sim62.py',['--output',dest/'preflight']),OUT/'native_preflight.log')
    if preflight.wait()!=0:raise RuntimeError('New candidate native preflight failed')
    assert read(dest/'preflight/native_preflight.json')['passed']
    model=start('initializing_navigation_semantics',[str(PY),str(dest/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),
        '--round',str(OUT/'semantic_round'),'--gpu','5','--context-surfaces','--config-per-case'],OUT/'navigation_semantics.log')
    ready(OUT/'semantic_round/semantic_worker_0_ready.json',model,300)
    first=start('running_local_r1',native(C/'run_sim62.py',['--output',case]),case/'isaac.log')
    if not consume(first,1,case):state['status']='local_navigation_failed';save();return
    state['status']='awaiting_first_local_review';save()
    review_file=OUT/'local_review_r1.json';began=time.monotonic()
    while not review_file.exists():
        if time.monotonic()-began>1800:raise TimeoutError('Independent first-run arrival review pending')
        time.sleep(1.)
    review=read(review_file)
    import hashlib
    assert review['result_sha256']==hashlib.sha256((case/'result.json').read_bytes()).hexdigest()
    if not review['passed']:
        state['status']='local_independent_review_failed';state['first_review']=review;save();return
    state['status']='preparing_frozen_repetitions';save()
    later=[prepare(i) for i in (2,3)]
    processes=[start(f'running_local_r{i}',native(C/'run_sim62.py',['--output',c]),c/'isaac.log') for i,(_,c) in zip((2,3),later)]
    passed=[consume(proc,i,c) for proc,i,(_,c) in zip(processes,(2,3),later)]
    state['status']='three_controller_arrivals_pending_independent_audit' if all(passed) else 'local_navigation_failed'
    state['finished_utc']=datetime.now(timezone.utc).isoformat();save()

if __name__=='__main__':
    try:main()
    except Exception as exc:
        state['status']='infrastructure_or_admission_failed';state['error']=repr(exc);save();raise
    finally:
        if (OUT/'semantic_round').exists():(OUT/'semantic_round/STOP_SEMANTICS').touch()
        if (OUT/'navigation_renderer').exists():(OUT/'navigation_renderer/STOP').touch()
        for proc in reversed(owned):
            try:proc.wait(timeout=45)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=15)
        for stream in streams:stream.close()
        state['owned_processes_exited']=all(p.poll() is not None for p in owned);save()
