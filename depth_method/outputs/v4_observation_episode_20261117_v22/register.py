import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v22';P=C.with_name('rgbd-v4-target-centered-v21')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
old=read(P/'source_sha256.json');names=set(old)|{'depth_method/rgbd_v4/'+n+'.py' for n in ['observation_config','observation_policy','workarea_view']}|{'depth_method/config/femto_depth_v4_target_centered_v22.json'}
hashes={n:sha(C/'source'/n) for n in sorted(names)};write(C/'source_sha256.json',hashes)
expected=read(P/'expected_test_cases.json')
for t in ET.parse(O/'targeted_02.xml').getroot().iter('testcase'):
 assert len(t)==0;expected.append(['depth_method.tests.test_v4_observation_episode',t.attrib['name']])
write(C/'expected_test_cases.json',sorted(expected))
r=read(P/'release.json');changed=[n for n in old if hashes[n]!=old[n]];added=sorted(names-set(old))
r.update(selected_version='rgbd-v4-target-centered-dev-v22',policy_revision='rgbd-v4-target-centered-dev-v22',source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),frozen_source_files=len(hashes),modified_parent_source_files=len(changed),added_parent_source_files=len(added),modified_parent_paths=changed,added_parent_paths=added,expected_engineering_tests=len(expected),pre_native_revision='bounded_workarea_observation_episode',new_numeric_tuning_parameters=0)
r['view_refresh_contract'].update(cropped_geometry_authority=False,clipped_accessory_workarea_requires_full_instance_ancestor=True,raw_vertical_or_actual_workarea_crop_still_rejected=True)
r['observation_episode_contract']=dict(one_receiver_applied_attempt_per_operation=True,heading_alone_is_not_view_success=True,existing_local_operation_time_limit_s=24,original_generic_reobserve_time_limit_s=3,current_RGBD_and_stopped_consensus_required=True,complete_extent_provenance_cannot_chain_from_cropped_views=True,stopped_window_available_before_front_confirmation=True,position_phase_survives_geometry_refresh_with_old_plan_released=True,pending_cooldown_cannot_replan_xy=True,stale_heading_has_no_arrival_authority=True)
write(C/'release.json',r)
print(json.dumps(dict(source_files=len(hashes),tests=len(expected),changed=len(changed),added=added)))
