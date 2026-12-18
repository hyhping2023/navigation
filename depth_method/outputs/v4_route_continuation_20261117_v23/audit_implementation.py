import ast,hashlib,json
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2]
C=R/'depth_method/candidates/rgbd-v4-target-centered-v23';P=C.with_name('rgbd-v4-target-centered-v22')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
def methods(path):
 tree=ast.parse(path.read_text().replace('v22','v23'))
 c=next(n for n in tree.body if isinstance(n,ast.ClassDef))
 return {n.name:ast.dump(n,include_attributes=False) for n in c.body if isinstance(n,ast.FunctionDef)}
a=methods(P/'source/depth_method/rgbd_v4/observation_policy.py');b=methods(C/'source/depth_method/rgbd_v4/route_policy.py')
names=['_lease_safe','_reverse_command_allowed','_align','update_semantics','_orient_staging','_select_view_turn','_observe_current_view','_travel','_begin_reobserve','_select_linear_action']
assert all(a[n]==b[n] for n in names)
old=read(P/'source/depth_method/config/femto_depth_v4_target_centered_v22.json');new=read(C/'source/depth_method/config/femto_depth_v4_target_centered_v23.json')
assert json.loads(json.dumps(new).replace('dev-v23','dev-v22'))==old
for name in ['fusion.py','associated_surface.py','workarea_view.py','action_budget.py','dual_map.py','surface_edge.py']:
 assert sha(P/'source/depth_method/rgbd_v4'/name)==sha(C/'source/depth_method/rgbd_v4'/name)
assert all(sha(p)==sha(C/'tests'/p.name) for p in (P/'tests').glob('test_*.py'))
protected=read(O/'protected_before.json');changed=[n for n,h in protected.items() if sha(R/n)!=h];assert not changed,changed
gate=read(O/'engineering_01/engineering_gate.json');assert gate['passed']==gate['total']==2497 and not gate['skipped'] and gate['all_tests_executed']
registry=read(R/'classroom_scene/current_evaluation.json');assert registry['navigation_runs']==84 and registry['semantic_model_calls']==19426
result=dict(passed=True,unchanged_methods_ast=names,all_numeric_profile_fields_unchanged=True,parent_test_files_unchanged=True,
 original_tests=2469,added_tests=28,old_protected_files=len(protected),changed_protected_files=changed,
 source_manifest_sha256=sha(C/'source_sha256.json'),gate_sha256=sha(O/'engineering_01/engineering_gate.json'),
 localization_fusion_unchanged=True,new_navigation_runs=0,model_calls=0,registry_unchanged=True)
(O/'implementation_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
