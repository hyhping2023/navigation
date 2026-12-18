"""Call the actual observation/control entry with archived frames, no actuator."""
from pathlib import Path
import json,sys
import numpy as np
from PIL import Image
from replay_failure import configuration,CASE,C,OUT,ROOT,sha,plain
from femto_dev.navigation import NativeFrame
from rgbd_v4.observation_policy import ObservationPolicy as UnifiedWorkareaPolicy
p=UnifiedWorkareaPolicy(configuration(),'board');results=[];inputs={}
try:
 for seq in range(6):
  if seq==3:p.stage=2;p.phase='transit'
  if seq==5:p.reset_goal_observation('sink')
  rgbp=CASE/'rgb'/f'{seq:06d}.png';depthp=CASE/'depth_f32'/f'{seq:06d}.npy'
  for path in (rgbp,depthp):inputs[str(path.relative_to(ROOT))]=sha(path)
  t=seq*.1;f=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(depthp),t,t,t,seq)
  packet=p.step_native(f,[0.,0.]);assert packet['v4']['revision'].endswith('v22')
  assert not hasattr(p,'center_recoveries') and not hasattr(p,'observation_moves')
  results.append(dict(sequence=seq,status=packet['status'],command=packet['command_vw'],stage=p.stage,
   category=p.category,recovery=packet['v4']['recovery'],geometry_version=packet['v4']['geometry_version']))
 result=dict(passed=True,scope='Six independent archived observations through actual native controller; stage and goal transitions are injected for interface coverage.',
  source_manifest_sha256=sha(C/'source_sha256.json'),navigation_runs=0,model_calls=0,actuator_connected=False,
  inputs_sha256=inputs,results=results)
 (OUT/'native_loop_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
 print(json.dumps(result,default=plain))
finally:p.shutdown()
