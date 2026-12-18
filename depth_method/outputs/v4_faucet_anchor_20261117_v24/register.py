import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
O=Path(__file__).resolve().parent;R=O.parents[2];C=R/'depth_method/candidates/rgbd-v4-target-centered-v24';P=C.with_name('rgbd-v4-target-centered-v23')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
old=read(P/'source_sha256.json');names=set(old)|{'depth_method/rgbd_v4/'+n+'.py' for n in ['faucet_config','faucet_policy','faucet_track']}|{'depth_method/config/femto_depth_v4_target_centered_v24.json'}
hashes={n:sha(C/'source'/n) for n in sorted(names)};write(C/'source_sha256.json',hashes)
expected=read(P/'expected_test_cases.json')
for t in ET.parse(O/'targeted_02.xml').getroot().iter('testcase'):
 assert len(t)==0;expected.append(['depth_method.tests.test_v4_faucet_anchor',t.attrib['name']])
write(C/'expected_test_cases.json',sorted(expected));r=read(P/'release.json');changed=[n for n in old if hashes[n]!=old[n]];added=sorted(names-set(old))
r.update(selected_version='rgbd-v4-target-centered-dev-v24',policy_revision='rgbd-v4-target-centered-dev-v24',
 source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),
 parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),
 frozen_source_files=len(hashes),modified_parent_source_files=len(changed),added_parent_source_files=len(added),
 modified_parent_paths=changed,added_parent_paths=added,expected_engineering_tests=len(expected),
 pre_native_revision='faucet_tracking_anchor_and_stopped_observation_handover',new_numeric_tuning_parameters=0)
r['faucet_anchor_contract']=dict(bootstrap_requires_complete_same_frame_sink_faucet_pair=True,
 measured_workarea_displacement=True,current_faucet_depth_and_same_instance_required=True,
 two_stopped_measurements_required=True,body_mask_depth_corroborates_surface_separately=True,
 clipped_body_does_not_invalidate_complete_associated_faucet=True,
 current_front_pair_and_original_freshness_required=True,view_episode_waits_for_stopped_consensus=True,
 geometry_update_keeps_same_applied_view_charge=True,no_GT_no_free_space=True)
write(C/'release.json',r)
print(json.dumps(dict(source_files=len(hashes),tests=len(expected),changed=changed,added=added)))
