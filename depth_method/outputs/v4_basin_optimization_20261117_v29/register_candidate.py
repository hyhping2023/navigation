import hashlib,json,xml.etree.ElementTree as ET
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v29';P=C.with_name('rgbd-v4-target-centered-v27')
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
cases=list(ET.parse(OUT/'targeted_02.xml').getroot().iter('testcase'))
assert len(cases)==22 and all(len(c)==0 for c in cases)
new={'depth_method/config/femto_depth_v4_target_centered_v29.json','depth_method/rgbd_v4/basin_config.py',
    'depth_method/rgbd_v4/basin_policy.py','depth_method/rgbd_v4/basin_track.py'}
old=read(P/'source_sha256.json');hashes={n:sha(C/'source'/n) for n in sorted(set(old)|new)}
expected=read(P/'expected_test_cases.json')+[['depth_method.tests.test_v4_basin_observation',t.attrib['name']] for t in cases]
write(C/'source_sha256.json',hashes);write(C/'expected_test_cases.json',sorted(expected))
release=read(P/'release.json');changed=[n for n in old if old[n]!=hashes[n]]
release.update(selected_version='rgbd-v4-target-centered-dev-v29',policy_revision='rgbd-v4-target-centered-dev-v29',
    source_manifest_sha256=sha(C/'source_sha256.json'),entry_sha256=sha(C/'run.py'),sim62_entry_sha256=sha(C/'run_sim62.py'),
    parent_source_manifest_sha256=sha(P/'source_sha256.json'),expected_test_cases_sha256=sha(C/'expected_test_cases.json'),
    frozen_source_files=len(hashes),expected_engineering_tests=len(expected),modified_parent_source_files=len(changed),
    added_parent_source_files=len(new),modified_parent_paths=changed,added_parent_paths=sorted(new),
    pre_native_revision='basin_observation_and_front_free_live_range',new_numeric_tuning_parameters=0)
release['basin_contract']=dict(prompt='black container',target='basin body',normal_required=False,
    first_sink_observation=True,radial_first_near_side_arc=True,radius_m=1.5,
    current_identity_separate_from_geometry_timestamp=True,route_anchor_stable_between_checkpoints=True,
    old_front_score_reported_separately=True,body_margin_and_all_brakes_unchanged=True,
    first_board_control_unchanged=True,arrival='visible_target_center_and_gap_v1')
write(C/'release.json',release)
(C/'README.md').write_text('Independent v29 basin observation candidate. Explicit entry only; default v17 unchanged.\n'
    'Sink uses black-container basin masks, radial/near-side observation, fresh identity separate from stable route geometry, current depth and image bearing.\n'
    'No fitted front, front yaw/age/readiness gate or fixed local forward-distance cap for sink. Original body, map, raw localization and every early-braking certificate remain.\n'
    'Board/fridge control remains the parent front-based branch. New sink arrival is image-centered near parking; old front alignment is an independent diagnostic.\n')
holdout=read(OUT/'static_perception_validation.json')
assert len(holdout['records'])==12 and all(r['targets']==1 and min(r['valid_mask_depth_returns'])>=20 for r in holdout['records'])
write(OUT/'holdout_validation.json',dict(passed=True,views=12,all_masks_manually_reviewed_as_basin=True,
    minimum_score=min(min(r['scores']) for r in holdout['records']),
    minimum_depth_returns=min(min(r['valid_mask_depth_returns']) for r in holdout['records']),
    prompt_frozen_before_view_selection=True,geometry_grid_selected_before_inference=True,
    no_navigation_success_claimed=True))
write(OUT/'registration.json',dict(candidate=str(C.relative_to(ROOT)),sources=len(hashes),tests=len(expected),
    parent_tests_byte_identical=all(sha(C/'tests'/p.name)==sha(p) for p in (P/'tests').glob('test_*.py')),
    changed=changed,added=sorted(new),navigation_runs=0))
print(json.dumps(dict(sources=len(hashes),tests=len(expected),changed=changed)))
