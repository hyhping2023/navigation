"""Freeze the new source and all inherited tests without changing old releases."""
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v26'
PARENT = CANDIDATE.with_name('rgbd-v4-target-centered-v25')
read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


old = read(PARENT / 'source_sha256.json')
added_names = {'depth_method/rgbd_v4/direct_faucet_policy.py',
               'depth_method/rgbd_v4/direct_faucet_config.py',
               'depth_method/config/femto_depth_v4_target_centered_v26.json'}
names = set(old) | added_names
hashes = {name: sha(CANDIDATE / 'source' / name) for name in sorted(names)}
write(CANDIDATE / 'source_sha256.json', hashes)
expected = read(PARENT / 'expected_test_cases.json')
for test in ET.parse(OUT / 'targeted_03.xml').getroot().iter('testcase'):
    assert len(test) == 0
    expected.append(['depth_method.tests.test_v4_direct_faucet', test.attrib['name']])
write(CANDIDATE / 'expected_test_cases.json', sorted(expected))
manifest = read(PARENT / 'release.json')
changed = [name for name in old if hashes[name] != old[name]]
manifest.update(selected_version='rgbd-v4-target-centered-dev-v26',
    policy_revision='rgbd-v4-target-centered-dev-v26',
    source_manifest_sha256=sha(CANDIDATE / 'source_sha256.json'),
    entry_sha256=sha(CANDIDATE / 'run.py'),
    sim62_entry_sha256=sha(CANDIDATE / 'run_sim62.py'),
    parent_source_manifest_sha256=sha(PARENT / 'source_sha256.json'),
    expected_test_cases_sha256=sha(CANDIDATE / 'expected_test_cases.json'),
    frozen_source_files=len(hashes), modified_parent_source_files=len(changed),
    added_parent_source_files=len(added_names), modified_parent_paths=changed,
    added_parent_paths=sorted(added_names), expected_engineering_tests=len(expected),
    pre_native_revision='direct_faucet_target_using_existing_board_localization',
    new_numeric_tuning_parameters=0)
manifest.pop('faucet_anchor_contract')
manifest.pop('faucet_entry_fix')
manifest['unified_contract']['front_associated_with_accepted_semantic_depth'] = 'board/fridge only; sink uses current nearby geometric front'
manifest['direct_faucet_contract'] = dict(
    semantic_task_category='sink', visual_target='faucet', plain_target_detection_transport=True,
    tracker='WorkareaViewTrack (same class as board)',
    first_basin_or_frame_detection_required=False, measured_basin_offset_used=False,
    faucet_median_height_association_gate=False, basin_mask_or_complete_body_seeds_required=False,
    same_frame_target_depth_required=True, original_instance_radius_preserved=True,
    original_stopped_pair_and_crop_policy_preserved=True,
    front_source='current measured depth near the faucet, original geometric fitting',
    front_semantic_identity_guaranteed=False, original_front_pair_and_freshness_preserved=True,
    original_native_body_and_all_early_brakes_preserved=True,
    removed_unused_config=['depth_v2.staged_approach'], GT_input=False,
    current_board_localization_unchanged=True, current_board_front_association_unchanged=True)
write(CANDIDATE / 'release.json', manifest)
print(json.dumps(dict(source_files=len(hashes), tests=len(expected), changed=changed,
    added=sorted(added_names))))
