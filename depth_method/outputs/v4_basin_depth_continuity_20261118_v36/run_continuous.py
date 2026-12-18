"""Run the original board-to-sink case only after three audited local passes."""
import importlib.util,json,os,shlex,subprocess,time
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v36';PY=R/'our_method/.venv/bin/python';COMPAT=R/'depth_method/compat/isaaclab3_sim62'
read=lambda p:json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1');owned=[];streams=[]
state=dict(status='checking_local_stability',attempts=1,automatic_retries=0,case='kitchen20_12')
def save():write(O/'continuous_status.json',state)
def run(command,log):
 with log.open('w') as f:subprocess.run(command,env=ENV,stdout=f,stderr=subprocess.STDOUT,check=True)
def start(command,log):
 f=log.open('w');streams.append(f);p=subprocess.Popen(command,env=ENV,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);owned.append(p);return p
def native(script,args,device='cpu'):
 cmd=['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(script),*map(str,args),'--device',device,'--kit_args=--/renderer/activeGpu=4 --/renderer/multiGpu/enabled=false --/plugins/carb.tasking.plugin/threadCount=8 --/plugins/omni.tbb.globalcontrol/maxThreadCount=8 --/app/settings/persistent=false']
 return ['docker','exec','--user','ubuntu','-e','CUDA_VISIBLE_DEVICES=4','-e','PYTHONDONTWRITEBYTECODE=1','-e','OPENBLAS_NUM_THREADS=1','-e','OMP_NUM_THREADS=1','team-gpu7','bash','-c','source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(cmd)]
def ready(path,proc,timeout=900):
 begin=time.monotonic()
 while not path.exists():
  if proc.poll() is not None:raise RuntimeError('Service exited before readiness')
  if time.monotonic()-begin>timeout:raise TimeoutError(str(path))
  time.sleep(.5)
def main():
 s=read(O/'local_suite_status.json');assert s['status']=='three_controller_arrivals_pending_independent_audit' and s['owned_processes_exited']
 assert read(O/'local_stability_validation.json')['passed']
 for i in (1,2,3):
  a=next(x for x in s['attempts'] if x['index']==i);case=R/a['case']
  assert read(O/f'local_review_r{i}.json')['passed']
  assert read(case/'actual_runtime_validation.json')['passed'] and read(case/'native_lease_validation.json')['passed']
 gate=R/s['engineering_gate'];assert read(gate)['synchronous_checks_passed']
 dest=R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v36_20261118_v1';assert not dest.exists()
 state['status']='preparing_original_continuous_case';save()
 run([str(PY),str(C/'run.py'),'--mode','prepare','--output',str(dest),'--case-id','kitchen20_12','--gate-receipt',str(gate)],O/'continuous_prepare.log')
 run(['docker','exec','--user','ubuntu','-e','PYTHONDONTWRITEBYTECODE=1','team-gpu7','bash','-c','source /home/ubuntu/isaaclab3-sim62.env\nexec '+shlex.join(['/home/ubuntu/envs/isaaclab3-sim6.2/bin/python',str(COMPAT/'scene_adapter.py'),'--root',str(R),'--output',str(dest)])],O/'continuous_scene.log')
 for name in ('runs/kitchen20_12/run_config.json','preflight/run_config.json'):
  p=dest/name;v=read(p);v.update(gpu=4,shared_renderer=str(O/'continuous_renderer'),renderer_process_ownership='owned RTX; one continuous native PhysX session');write(p,v)
 case=dest/'runs/kitchen20_12';round=O/'continuous_semantic_round';round.mkdir(exist_ok=False);(round/'continuous_case12').symlink_to(case,target_is_directory=True)
 renderer=start(native(COMPAT/'renderer_service.py',['--output',O/'continuous_renderer','--scene',dest/'scene_input.usda','--camera-template',R/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/camera_bootstrap.json','--backend','isaacsim_rtx','--audit-body-poses'],device='cuda:0'),O/'continuous_renderer.log')
 ready(O/'continuous_renderer/ready.json',renderer)
 run(native(C/'run_sim62.py',['--output',dest/'preflight']),O/'continuous_preflight.log');assert read(dest/'preflight/native_preflight.json')['passed']
 model=start([str(PY),str(dest/'frozen_source/depth_method/scripts/serve_femto_three_stage_semantics.py'),'--round',str(round),'--gpu','5','--context-surfaces','--config-per-case'],O/'continuous_semantics.log');ready(round/'semantic_worker_0_ready.json',model,300)
 state.update(status='running_original_continuous_case',output=str(dest.relative_to(R)),case=str(case.relative_to(R)));save()
 proc=start(native(C/'run_sim62.py',['--output',case]),case/'isaac.log');code=proc.wait()
 if not(case/'result.json').exists():raise RuntimeError('No completed result; preserve failure without retry')
 state.update(status='completed_pending_independent_audit',returncode=code,result=read(case/'result.json'));save()
finally_placeholder=None
if __name__=='__main__':
 try:main()
 except Exception as e:state.update(status='failed_or_infrastructure_issue',error=repr(e));save();raise
 finally:
  for path in (O/'continuous_semantic_round/STOP_SEMANTICS',O/'continuous_renderer/STOP'):
   if path.parent.exists():path.touch()
  for p in reversed(owned):
   try:p.wait(timeout=45)
   except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=15)
  for f in streams:f.close()
  state['owned_processes_exited']=all(p.poll() is not None for p in owned);save()
