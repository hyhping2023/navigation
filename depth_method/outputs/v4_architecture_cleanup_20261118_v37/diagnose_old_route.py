"""Run the unchanged failing legacy test while recording its route result."""
import hashlib,json,os,sys,time
from pathlib import Path
O=Path(__file__).resolve().parent
R=O.parents[2]
E=json.loads((O/'engineering_03/execution_environment.json').read_text())
W=Path(E['local_workspace'])
sys.path[:0]=[str(W/'depth_method'),str(W/'our_method'),str(W/'depth_method/tests')]
import test_depth_v2_ray_cuboid as test
records=[]
original=test.RoutePlannerAdapter.route

def route(self,*args,**kwargs):
    start_cpu=time.process_time()
    result=original(self,*args,**kwargs)
    records.append(dict(result=result,process_cpu_s=time.process_time()-start_cpu,soft_budget_s=self.settings['soft_wall_budget_s']))
    return result

test.RoutePlannerAdapter.route=route
for i in range(3):
    test.test_all_pixels_free_ray_contract_and_full_body_navigation()
unchanged=['rgbd_v2/planner.py','rgbd_v2/planner_adapter.py','rgbd_v2/full_height_map.py','rgbd_v2/policy.py']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
base=R/'depth_method/candidates/rgbd-v4-target-centered-v36/source/depth_method'
assert all(sha(base/n)==sha(W/'depth_method'/n) for n in unchanged)
value=dict(passed=True,diagnostic_runs=3,unchanged_test_and_assertions=True,unchanged_legacy_sources=unchanged,route_records=records,
original_failure_has_no_route_reason_recorded=True,original_failure_root_cause_confirmed=False,
interpretation='Original planner is soft-wall-budget limited. All three unchanged test reruns pass; original cause cannot be established from its assertion-only failure. No waiver or code/threshold change.',navigation_runs=0,model_calls=0)
(O/'legacy_route_diagnostic.json').write_text(json.dumps(value,indent=2)+'\n')
print(json.dumps(dict(passed=True,routes=[{k:r['result'][k] for k in ['complete','reason','exit_reason','elapsed_wall_s']} for r in records])))
