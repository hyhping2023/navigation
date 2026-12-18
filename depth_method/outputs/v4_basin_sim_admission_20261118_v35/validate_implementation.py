import ast,hashlib,json,sys
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v35';P=C.with_name('rgbd-v4-target-centered-v34');S=C/'source/depth_method';Q=P/'source/depth_method'
sys.path[:0]=[str(S),str(C/'source/our_method')]
from rgbd_v4.simulated_admission import qualify
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text())
assert (S/'rgbd_v4/basin_sim_policy.py').read_text()==(Q/'rgbd_v4/basin_front_policy.py').read_text().replace('BasinFrontReferencePolicy','BasinSimPolicy').replace('v34','v35')
a=read(S/'config/femto_depth_v4_target_centered_v35.json');b=read(Q/'config/femto_depth_v4_target_centered_v34.json')
assert json.dumps(a,sort_keys=True).replace('dev-v35','dev-v34')==json.dumps(b,sort_keys=True)
core=['basin_front_track.py','basin_plane.py','basin_arrival.py','fusion.py','dual_map.py','route_memory.py','route_tracking.py']
assert all(sha(S/'rgbd_v4'/n)==sha(Q/'rgbd_v4'/n) for n in core)
new=ast.parse((S/'sim62_qualified/entry.py').read_text());old=ast.parse((R/'depth_method/compat/isaaclab3_sim62/entry.py').read_text());nodes=lambda t:{n.name:ast.dump(n) for n in t.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
x,y=nodes(new),nodes(old);changed=[k for k in x if x[k]!=y[k]];assert changed==['validate_job'];assert sha(S/'sim62_qualified/sensor_bridge.txt')==sha(R/'depth_method/compat/isaaclab3_sim62/sensor_bridge.txt')
oldout=O.with_name('v4_basin_front_20261118_v34');gate=read(oldout/'engineering_03/engineering_gate.json');q=qualify(gate,oldout/'engineering_03/engineering_tests.xml',read(P/'expected_test_cases.json'),b)
assert q['passed'] and not q['all_checks_passed'] and q['applicable_total']==q['applicable_passed']==2624
v=dict(passed=True,navigation_policy_exactly_parent_modulo_revision_and_class_name=True,numeric_configuration_unchanged=True,core_sources_byte_identical=core,changed_adapter_functions=changed,sensor_bridge_byte_identical=True,actual_prior_complete_XML_probe=q,probe_is_not_new_native_execution=True,source_manifest_files=len(read(C/'source_sha256.json')))
(O/'implementation_validation.json').write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v[k] for k in ['passed','numeric_configuration_unchanged','changed_adapter_functions','source_manifest_files']}))
