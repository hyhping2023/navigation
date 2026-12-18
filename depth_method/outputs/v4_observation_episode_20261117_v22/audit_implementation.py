import ast,hashlib,json
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v22';P=C.with_name('rgbd-v4-target-centered-v21')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def methods(path):
 tree=ast.parse(path.read_text().replace('v21','v22'))
 c=next(n for n in tree.body if isinstance(n,ast.ClassDef))
 return {n.name:ast.dump(n,include_attributes=False) for n in c.body if isinstance(n,ast.FunctionDef)}
a=methods(P/'source/depth_method/rgbd_v4/unified_policy.py');b=methods(C/'source/depth_method/rgbd_v4/observation_policy.py')
names=['_lease_safe','_reverse_command_allowed','_select_body_recovery','_select_linear_action','_transit_command','_align']
assert all(a[n]==b[n] for n in names)
old=read(P/'source/depth_method/config/femto_depth_v4_target_centered_v21.json');new=read(C/'source/depth_method/config/femto_depth_v4_target_centered_v22.json')
assert json.loads(json.dumps(new).replace('dev-v22','dev-v21'))==old
assert all(sha(p)==sha(C/'tests'/p.name) for p in (P/'tests').glob('test_*.py'))
protected=read(O/'protected_before.json');assert all(sha(R/n)==h for n,h in protected.items())
gate=read(O/'engineering_01/engineering_gate.json');assert gate['passed']==gate['total']==2469 and not gate['skipped'] and gate['all_tests_executed']
registry=read(R/'classroom_scene/current_evaluation.json');assert registry['navigation_runs']==83 and registry['semantic_model_calls']==19213
result=dict(passed=True,unchanged_methods_ast=names,all_numeric_profile_fields_unchanged=True,parent_test_files_unchanged=True,original_tests=2434,added_tests=35,old_protected_files=len(protected),source_manifest_sha256=sha(C/'source_sha256.json'),gate_sha256=sha(O/'engineering_01/engineering_gate.json'),new_navigation_runs=0,model_calls=0,registry_unchanged=True)
(O/'implementation_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
