import json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v21';P=C.with_name('rgbd-v4-target-centered-v20')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
old=read(P/'source_sha256.json');names=set(old)
names.update('depth_method/rgbd_v4/'+n+'.py' for n in ('unified_config','unified_policy','associated_surface','action_budget','workarea_control'))
names.add('depth_method/config/femto_depth_v4_target_centered_v21.json')
hashes={n:sha(C/'source'/n) for n in sorted(names)};write(C/'source_sha256.json',hashes)
expected=read(P/'expected_test_cases.json')
for t in ET.parse(OUT/'targeted_01.xml').getroot().iter('testcase'):
 assert len(t)==0
 expected.append(['depth_method.tests.test_v4_unified_rules',t.attrib['name']])
write(C/'expected_test_cases.json',sorted(expected))
r=read(P/'release.json')
for key in ('completed_view_bridge_contract','staging_plan_contract','edge_recovery_contract'):r.pop(key,None)
changed=[n for n in old if hashes[n]!=old[n]];added=sorted(names-set(old))
r.update(selected_version='rgbd-v4-target-centered-dev-v21',policy_revision='rgbd-v4-target-centered-dev-v21',
 source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),
 parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),
 frozen_source_files=len(hashes),modified_parent_source_files=len(changed),added_parent_source_files=len(added),
 modified_parent_paths=changed,added_parent_paths=added,expected_engineering_tests=len(expected),
 pre_native_revision='associated_surface_unified_geometry_receiver_applied_recovery',
 new_numeric_tuning_parameters=0,removed_profile_fields=['maximum_center_recoveries','maximum_observation_moves'],
 removed_operable_fields=['clipped_staging_view_reposition','preserve_pending_view_goal','combined_clipped_view_move','completed_view_depth_bridge','completed_view_bridge_max_s','completed_view_bridge_max_translation_m','completed_view_bridge_support_interval_s','completed_view_bridge_min_sources'],
 unified_contract=dict(front_associated_with_accepted_semantic_depth=True,current_depth_required=True,
  local_and_planning_geometry_share_reference=True,material_geometry_change_invalidates_plans=True,
  local_edge_stopped_pair_and_original_age_preserved=True,recovery_count_basis='receiver_applied_nonzero_after_certified_request',
  bounded_recovery_lengths='shortest_clear_length_up_to_original_24cm',execution_gate='original_full_height_padded_body_and_all_early_brakes',
  circle_role='route_staging_and_recovery_destination_selection',legacy_observation_override_chain_removed=True,
  original_map_evidence_and_localization_acceptance_unchanged=True))
r['pre_entry_joint_heading_contract']['motion_gate_unchanged']=False
r['pre_entry_joint_heading_contract']['native_body_and_all_early_brakes_unchanged']=True
write(C/'release.json',r)
print(json.dumps(dict(source_files=len(hashes),tests=len(expected),changed=len(changed),added=added)))
