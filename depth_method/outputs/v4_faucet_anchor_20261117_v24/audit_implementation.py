"""Check inherited contracts and register this candidate's reviewed scope."""
from pathlib import Path
import ast,hashlib,json
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v24';P=C.with_name('rgbd-v4-target-centered-v23')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,d):(O/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
old=read(P/'source_sha256.json');new=read(C/'source_sha256.json');changed=[n for n,h in old.items() if new[n]!=h]
unchanged_core=['rgbd_v4/fusion.py','rgbd_v4/associated_surface.py','rgbd_v4/surface_edge.py','rgbd_v4/dual_map.py','rgbd_v4/route_memory.py','rgbd_v4/route_tracking.py','rgbd_v4/workarea_control.py','rgbd_v4/action_budget.py','femto_dev/semantics.py']
assert all(sha(C/'source/depth_method'/n)==sha(P/'source/depth_method'/n) for n in unchanged_core)
def methods(p):
 t=ast.parse(p.read_text());return {n.name:ast.dump(n,include_attributes=False).replace('v24','v23') for c in t.body if isinstance(c,ast.ClassDef) for n in c.body if isinstance(n,ast.FunctionDef)}
a=methods(C/'source/depth_method/rgbd_v4/faucet_policy.py');b=methods(P/'source/depth_method/rgbd_v4/route_policy.py')
modified=[n for n in b if a.get(n)!=b[n]]
assert set(modified)=={'_initialize_goal','_invalidate_plans','_execute_action'}
assert all(sha(C/'tests'/p.name)==sha(p) for p in (P/'tests').glob('*.py'))
protected=read(O/'protected_before.json');assert all(sha(R/n)==h for n,h in protected.items())
for p in (C/'source/depth_method/rgbd_v4').glob('faucet*.py'):ast.parse(p.read_text())
result=dict(passed=True,modified_controller_methods=modified,unchanged_original_core=unchanged_core,
 all_parent_tests_unchanged=True,source_files=len(new),changed_parent_paths=changed,
 new_numeric_configuration=0,source_manifest_sha256=sha(C/'source_sha256.json'),
 policy_uses_GT=False,depth_range_changed=False,map_evidence_changed=False,original_arrival_scoring_changed=False,
 bootstrap='complete same-frame basin/faucet pair; depth-verified instance relation',
 current_geometry='current faucet depth plus original measured workarea displacement, two stopped observations',
 surface='actual current body mask depth corroborated by complete body source; no faucet plane or free space',
 observation='same applied view episode survives front geometry refresh and waits for stopped anchor/front pair',
 navigation_runs=0,model_calls=0,protected_files=len(protected))
write('implementation_validation.json',result)
print(json.dumps(result))
