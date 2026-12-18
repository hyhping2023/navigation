"""Measured synthetic counterexample outputs; not real navigation evidence."""
import json,sys,math
from pathlib import Path
import numpy as np
from replay_failure import C,OUT,sha,plain
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4.unified_policy import UnifiedWorkareaPolicy
from rgbd_v4.associated_surface import associated_points
from rgbd_v4.edge_reference import fit_front_edges
from types import SimpleNamespace
config=load_nav3d(C/'source/depth_method/config/femto_depth_v4_target_centered_v21.json')
p=UnifiedWorkareaPolicy(config,'board')
def frame(s=1,t=100.):return SimpleNamespace(sequence=s,time_s=t)
def occupy(x,y):
 i,j=p.grid.cells(np.array([[x,y]]))[0];p.grid.occupied[i,j,0]=True;p.grid.revision+=1
try:
 p.stage=2;p.phase='transit';p.grid.time=100.;p.grid.current_pose=np.zeros(3)
 p.grid.stable_free_at.fill(10.);p.grid.local_free_at.fill(-np.inf);p.grid.occupied.fill(False)
 p.checker.anchor=None;p.odometry.stationary_rotation=False;p.grid.revision+=1
 def panel(center,yaw,width,height,nx,nz):
  tangent=np.array([-math.sin(yaw),math.cos(yaw)])
  along,z=np.meshgrid(np.linspace(-width/2,width/2,nx),np.linspace(*height,nz))
  xy=np.array(center)[None,:]+along.ravel()[:,None]*tangent
  return np.column_stack([xy,z.ravel()])
 own=panel([.85,0.],0.,.32,(.81,.89),24,8)
 other=panel([.8,.25],math.radians(30),.7,(.65,1.05),50,24);cloud=np.vstack([own,other])
 old=fit_front_edges(cloud,[1.,0.,.85],[0.,0.],p.op)[0]
 new=fit_front_edges(associated_points(cloud,own,p.op['region_update_limit_m']),[1.,0.,.85],[0.,0.],p.op)[0]
 edge=dict(old_yaw_deg=math.degrees(old['yaw']),associated_yaw_deg=math.degrees(new['yaw']),semantic_seed_samples=len(own),total_points=len(cloud))
 occupy(.16,.41);occupy(-.65,.025);circle=p._refresh_circle()
 fixed=[dict(length_m=x,clear=circle.clear([x,0.,0.],.015)) for x in [-.24,.24]]
 assert p._select_body_recovery(frame(),np.zeros(3));path=p.transit_path.copy();cmd=p._execute_action(frame(),np.zeros(3),True)
 route=dict(old_fixed_endpoints=fixed,path=path,length_m=float(np.linalg.norm(path[-1]-path[0])),command_vw=cmd,
  all_early_brakes=p._gate(np.zeros(3),cmd),attempts_before_feedback=p.recovery.attempts)
 p.recovery.observe_applied(frame(2,100.1),cmd);route['attempts_after_applied_feedback']=p.recovery.attempts
 p.recovery.issue(frame(2,100.1),cmd);p.recovery.observe_applied(frame(3,100.2),cmd)
 route['attempts_after_second_feedback']=p.recovery.attempts
 p.stage=3;p.phase='entry_turn';cmd=np.array([0.,.03]);smallturn=dict(circle_clear=circle.clear(np.zeros(3)),
  command_vw=cmd,actual_body_all_brakes=p._gate(np.zeros(3),cmd))
 result=dict(passed=True,scope='Synthetic audit counterexamples, actual fitter/controller/native gate; feedback is deliberately injected test data.',
  source_manifest_sha256=sha(C/'source_sha256.json'),navigation_runs=0,model_calls=0,
  edge_identity=edge,short_recovery=route,small_turn=smallturn)
 assert abs(edge['associated_yaw_deg'])<3 and route['all_early_brakes'] and route['attempts_before_feedback']==0 and route['attempts_after_second_feedback']==1
 assert smallturn['actual_body_all_brakes'] and not smallturn['circle_clear']
 (OUT/'audit_regression_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
 print(json.dumps(result,default=plain))
finally:p.shutdown()
