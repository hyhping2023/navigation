import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v36';P=C.with_name('rgbd-v4-target-centered-v35')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
cases=list(ET.parse(O/'targeted_01.xml').getroot().iter('testcase'));assert len(cases)==8 and all(len(c)==0 for c in cases)
new={'depth_method/config/femto_depth_v4_target_centered_v36.json','depth_method/rgbd_v4/basin_depth_config.py','depth_method/rgbd_v4/basin_depth_policy.py','depth_method/rgbd_v4/basin_depth_track.py'}
old=read(P/'source_sha256.json');hashes={n:sha(C/'source'/n) for n in sorted(set(old)|new)}
expected=read(P/'expected_test_cases.json')+[['depth_method.tests.'+t.attrib['classname'].split('.')[-1],t.attrib['name']] for t in cases]
write(C/'source_sha256.json',hashes);write(C/'expected_test_cases.json',sorted(expected));changed=[n for n in old if old[n]!=hashes[n]];release=read(P/'release.json')
release.update(selected_version='rgbd-v4-target-centered-dev-v36',policy_revision='rgbd-v4-target-centered-dev-v36',source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),frozen_source_files=len(hashes),expected_engineering_tests=len(expected),modified_parent_source_files=len(changed),added_parent_source_files=len(new),modified_parent_paths=changed,added_parent_paths=sorted(new),pre_native_revision='current_registered_depth_continuity_keeps_confirmed_static_basin_identity',new_numeric_tuning_parameters=0)
release['basin_contract'].update(current_registered_depth_can_confirm_retained_same_basin=True,current_depth_matching_distance_uses_original_region_update_limit_m=True,semantic_and_current_depth_identity_sources_explicitly_distinguished=True,parking_and_final_aim_use_same_measured_front_center=True,center_source='same_frame_complete_basin_mask_depth_front_plane_extent_midpoint',later_complete_views_refresh_identity_without_moving_installed_front_center=True)
write(C/'release.json',release);(C/'README.md').write_text('Independent v34 measured basin-front centre experiment. Default v17 unchanged.\nThe original 1.5m stopped checkpoint supplies one complete-mask 3D front-plane extent midpoint used consistently for parking and final aiming.\nSubsequent current RGB-D confirms identity; original geometry timestamps, graph anchors and all body/braking checks remain.\nNo additional observation round, semantic part pairing, ground-truth policy input or numeric tuning parameter.\n')
assert all(sha(C/'tests'/p.name)==sha(p) for p in (P/'tests').glob('test_*.py'))
assert all(sha(R/n)==h for n,h in read(O/'protected_before.json').items())
write(O/'registration.json',dict(sources=len(hashes),tests=len(expected),changed=changed,added=sorted(new),parent_tests_byte_identical=True,parent_candidate_unchanged=True,navigation_runs=0))
print(json.dumps(dict(sources=len(hashes),tests=len(expected))))
