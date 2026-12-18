import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v33';P=C.with_name('rgbd-v4-target-centered-v32')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
cases=list(ET.parse(OUT/'targeted_01.xml').getroot().iter('testcase'))
assert len(cases)==8 and all(len(c)==0 for c in cases)
new={'depth_method/config/femto_depth_v4_target_centered_v33.json','depth_method/rgbd_v4/basin_parked_config.py',
    'depth_method/rgbd_v4/basin_parked_policy.py','depth_method/rgbd_v4/basin_mission_track.py'}
old=read(P/'source_sha256.json');hashes={n:sha(C/'source'/n) for n in sorted(set(old)|new)}
expected=read(P/'expected_test_cases.json')+[['depth_method.tests.'+t.attrib['classname'].split('.')[-1],t.attrib['name']] for t in cases]
assert all(t[0] in ('depth_method.tests.test_v4_basin_parked',) for t in expected[-8:]),expected[-8:]
write(C/'source_sha256.json',hashes);write(C/'expected_test_cases.json',sorted(expected))
changed=[n for n in old if old[n]!=hashes[n]];release=read(P/'release.json')
release.update(selected_version='rgbd-v4-target-centered-dev-v33',policy_revision='rgbd-v4-target-centered-dev-v33',
    source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),
    parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),
    frozen_source_files=len(hashes),expected_engineering_tests=len(expected),modified_parent_source_files=len(changed),
    added_parent_source_files=len(new),modified_parent_paths=changed,added_parent_paths=sorted(new),
    pre_native_revision='complete_parking_facing_and_same_mission_basin_reference',new_numeric_tuning_parameters=0)
release['basin_contract'].update(optional_3d_orientation_guides_stage2_pose=True,
    front_freshness_gate=False,stage2_pose_completed_before_final_servo_if_orientation_available=True,
    current_depth_and_all_body_brakes_unchanged=True,coarse_observation_selection_unchanged=True,
    arrival='complete_reference_with_current_identity_and_depth_v1',
    geometry_and_identity_timestamps_separate=True,confirmation_counts_actual_identity_sources=True,
    parked_pose_facing_before_final_servo=True,geometry_reference_uses_existing_transit_memory_s=240.0,
    current_identity_max_age_s=1.0,old_board_entry_reference_limit_unchanged=True)
write(C/'release.json',release)
(C/'README.md').write_text('Independent v33 complete parking pose and same-mission basin reference experiment. Default v17 unchanged.\n'
    'The near stopped target checkpoint supplies an optional 3D wall orientation, stored with its original graph anchor and timestamp.\n'
    'Stage2 prefers a parking position along that direction; actual stopped route completion hands to the original center/depth final servo.\n'
    'No front freshness/readiness gate or semantic frame pairing is added. Missing orientation retains radial fallback.\n'
    'Original circle/routes, real obstacles, localization and every native body/early-braking certificate remain.\n'
    'The actual parked pose faces the basin before handover; basin complete references use the existing240s mission memory, current identity still1s.\n'
    'Arrival uses the actual current identity age separately from the retained complete geometry age; confirmation counts real identity source IDs. No source timestamp is renewed.\n')
assert all(sha(C/'tests'/p.name)==sha(p) for p in (P/'tests').glob('test_*.py'))
assert all(sha(ROOT/n)==h for n,h in read(OUT/'protected_before.json').items())
write(OUT/'registration.json',dict(sources=len(hashes),tests=len(expected),changed=changed,added=sorted(new),
    parent_tests_byte_identical=True,parent_candidate_unchanged=True,navigation_runs=0))
print(json.dumps(dict(sources=len(hashes),tests=len(expected))))
