"""Freeze v27 and retain every original test and source registration."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v27';P=C.with_name('rgbd-v4-target-centered-v26')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
old=read(P/'source_sha256.json')
added={'depth_method/rgbd_v4/transfer_observation_policy.py',
    'depth_method/rgbd_v4/transfer_observation_config.py',
    'depth_method/config/femto_depth_v4_target_centered_v27.json'}
hashes={n:sha(C/'source'/n) for n in sorted(set(old)|added)}
write(C/'source_sha256.json',hashes)
expected=read(P/'expected_test_cases.json')
for t in ET.parse(OUT/'targeted_02.xml').getroot().iter('testcase'):
    assert len(t)==0
    expected.append(['depth_method.tests.test_v4_transfer_observation',t.attrib['name']])
write(C/'expected_test_cases.json',sorted(expected))
changed=[n for n in old if hashes[n]!=old[n]]
manifest=read(P/'release.json')
manifest.update(selected_version='rgbd-v4-target-centered-dev-v27',policy_revision='rgbd-v4-target-centered-dev-v27',
    source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),
    sim62_entry_sha256=sha(C/'run_sim62.py'),parent_source_manifest_sha256=sha(P/'source_sha256.json'),
    expected_test_cases_sha256=sha(C/'expected_test_cases.json'),frozen_source_files=len(hashes),
    modified_parent_source_files=len(changed),added_parent_source_files=len(added),
    modified_parent_paths=changed,added_parent_paths=sorted(added),expected_engineering_tests=len(expected),
    pre_native_revision='next_goal_reachable_observation_disk_before_front_staging',new_numeric_tuning_parameters=1)
manifest['transfer_observation_contract']=dict(radius_m=1.5,distance='horizontal base reference to target projection',
    enabled_after_first_goal_only=True,front_required_for_coarse_transfer=False,
    original_reserved_routes_and_native_all_brakes=True,coarse_target_stable_during_transfer=True,
    face_target_then_stopped_pair=True,checkpoint_rebuilds_region_and_front_even_under_old_center_threshold=True,
    original_near_front_stopped_pair_and_age=True,planned_observation_uses_recovery_budget=False,
    original_map_localization_and_arrival_scores=True,GT_input=False)
write(C/'release.json',manifest)
print(json.dumps(dict(source_files=len(hashes),tests=len(expected),changed=changed,added=sorted(added))))
