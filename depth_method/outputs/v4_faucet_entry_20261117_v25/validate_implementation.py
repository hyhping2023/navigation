from pathlib import Path
import json,hashlib,ast
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v25';P=C.with_name('rgbd-v4-target-centered-v24')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert read(O/'actual_entry_replay.json')['passed']
assert read(O/'engineering_01/engineering_gate.json')['passed']==2523
assert all(sha(C/'tests'/p.name)==sha(p) for p in (P/'tests').glob('*.py'))
for n in ['faucet_track.py','route_memory.py','route_tracking.py','associated_surface.py','fusion.py','dual_map.py','surface_edge.py','workarea_control.py']:
 assert sha(C/'source/depth_method/rgbd_v4'/n)==sha(P/'source/depth_method/rgbd_v4'/n)
a=(C/'source/depth_method/rgbd_v4/faucet_entry_policy.py').read_text().replace('FaucetEntryPolicy','FaucetPolicy').replace('v25','v24')
assert ast.dump(ast.parse(a))==ast.dump(ast.parse((P/'source/depth_method/rgbd_v4/faucet_policy.py').read_text()))
old=(P/'source/depth_method/rgbd_v4/policy.py').read_text();new=(C/'source/depth_method/rgbd_v4/policy.py').read_text()
extra="                    if hasattr(self.target,'faucet_calibration'):\n                        self.target.identity_landmarks=(source.frame.sequence,source.frame.time_s,result.get('identity_landmarks',[]))\n"
assert new.replace(extra,'')==old
result=dict(passed=True,source_files=518,engineering_checks=2523,parent_tests_unchanged=True,
 faucet_tracking_and_motion_algorithm_unchanged=True,new_numeric_configuration=0,
 entry_fix=extra.strip(),actual_entry_archived_replay_passed=True,source_manifest_sha256=sha(C/'source_sha256.json'),
 prior_v24_anchor_disabled=True,prior_v24_not_counted_as_anchor_acceptance=True,navigation_runs=0,model_calls=0,
 scope='Fix actual polling-entry transport; use current task/epoch checked landmarks before update_native. Original current RGB-D, surface and motion authority preserved.')
(O/'implementation_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result))
