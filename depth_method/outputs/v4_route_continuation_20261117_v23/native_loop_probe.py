"""Actual native controller interface, six archived frames, no actuator."""
import json,numpy as np
from PIL import Image
from replay_current import C,CASE,O,R,sha,plain,read,RoutePolicy,NativeFrame
cfg=read(CASE/'derived_config.json');n=cfg['development']['stage2_navigation']
n['revision']=n['implementation_revision']=n['v4']['revision']='rgbd-v4-target-centered-dev-v23'
p=RoutePolicy(cfg,'board');results=[];inputs={}
try:
 for seq in range(6):
  if seq==3:p.stage=2;p.phase='transit'
  if seq==5:p.reset_goal_observation('sink')
  rgbp=CASE/'rgb'/f'{seq:06d}.png';dp=CASE/'depth_f32'/f'{seq:06d}.npy'
  for f in [rgbp,dp]:inputs[str(f.relative_to(R))]=sha(f)
  t=seq*.1;f=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(dp),t,t,t,seq)
  packet=p.step_native(f,[0.,0.]);assert packet['v4']['revision'].endswith('v23')
  assert 'route_tracking' in packet['v4'] and not packet['v4']['recovery']['time_expiry_grants_route']
  results.append(dict(sequence=seq,stage=p.stage,category=p.category,status=packet['status'],command=packet['command_vw'],recovery=packet['v4']['recovery']))
 result=dict(passed=True,navigation_runs=0,model_calls=0,actuator_connected=False,source_manifest_sha256=sha(C/'source_sha256.json'),
  scope='Six archived frames through native entry; stage/goal changes explicitly injected, not continuous navigation.',inputs_sha256=inputs,results=results)
 (O/'native_loop_validation.json').write_text(json.dumps(result,indent=2,default=plain)+'\n');print(json.dumps(dict(passed=True,frames=len(results))))
finally:p.shutdown()
