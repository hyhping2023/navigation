import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2]
C=R/'depth_method/candidates/rgbd-v4-target-centered-v23';P=C.with_name('rgbd-v4-target-centered-v22')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
old=read(P/'source_sha256.json')
names=set(old)|{'depth_method/rgbd_v4/'+n+'.py' for n in ['route_config','route_policy','route_memory','route_tracking']}|{'depth_method/config/femto_depth_v4_target_centered_v23.json'}
hashes={n:sha(C/'source'/n) for n in sorted(names)};write(C/'source_sha256.json',hashes)
expected=read(P/'expected_test_cases.json')
for t in ET.parse(O/'targeted_02.xml').getroot().iter('testcase'):
 assert len(t)==0;expected.append(['depth_method.tests.test_v4_route_continuation',t.attrib['name']])
write(C/'expected_test_cases.json',sorted(expected))
r=read(P/'release.json');changed=[n for n in old if hashes[n]!=old[n]];added=sorted(names-set(old))
r.update(selected_version='rgbd-v4-target-centered-dev-v23',policy_revision='rgbd-v4-target-centered-dev-v23',
 source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),
 parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),
 frozen_source_files=len(hashes),modified_parent_source_files=len(changed),added_parent_source_files=len(added),
 modified_parent_paths=changed,added_parent_paths=added,expected_engineering_tests=len(expected),
 pre_native_revision='reserved_route_following_and_recovery_continuation',new_numeric_tuning_parameters=0)
r['route_continuation_contract']=dict(existing_tracking_reserve_m=.015,existing_half_control_interval_cover_m=.0025,
 existing_replan_deviation_m=.012,far_segment_tracks_route=True,finite_endpoint_uses_existing_lookahead=True,
 stopped_clearance_connector_required=True,point_blacklist_removed=True,failed_routes_are_map_anchored=True,
 time_expiry_never_grants_route=True,current_reserved_route_recertification_required=True,
 body_recovery_proposal_checks_continuation=True,actual_recovery_stop_rechecks_continuation=True,
 unchanged_native_body_and_all_early_brakes=True,unchanged_three_receiver_applied_attempts=True,
 localization_fusion_unchanged=True)
write(C/'release.json',r)
print(json.dumps(dict(source_files=len(hashes),tests=len(expected),changed=changed,added=added)))
