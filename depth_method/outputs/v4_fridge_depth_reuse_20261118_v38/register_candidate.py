"""Bind v38 to its complete sources and preserved v37 regression suite."""
import hashlib
import json
from pathlib import Path

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
BASE = ROOT/'depth_method/candidates/rgbd-v4-target-centered-v37'
TARGET = BASE.with_name('rgbd-v4-target-centered-v38')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')

parent = read(BASE/'source_sha256.json')
assert all(sha(BASE/'source'/name) == value for name, value in parent.items())
added = ['depth_method/config/femto_depth_v4_target_centered_v38.json',
         'depth_method/rgbd_v4/fridge_continuity.py']
hashes = {name:sha(TARGET/'source'/name) for name in sorted(set(parent) | set(added))}
changed = [name for name in parent if hashes[name] != parent[name]]
expected_changes = {'depth_method/femto_dev/stage2_nav3d.py', 'depth_method/rgbd_v2/plane_navigation.py',
    'depth_method/rgbd_v4/configuration.py', 'depth_method/rgbd_v4/navigation_core.py',
    'depth_method/rgbd_v4/operable_config.py', 'depth_method/rgbd_v4/receiver.py',
    'depth_method/scripts/run_femto_nav3d_native.py'}
assert set(changed) == expected_changes
assert all(sha(p)==sha(TARGET/'tests'/p.name) for p in (BASE/'tests').glob('test_*.py'))
old_profile = read(BASE/'source/depth_method/config/femto_depth_v4_target_centered_v37.json')
new_profile = read(TARGET/'source'/added[0])
old_revision = 'rgbd-v4-target-centered-dev-v37'
new_revision = 'rgbd-v4-target-centered-dev-v38'
assert json.dumps(new_profile).replace(new_revision,old_revision) == json.dumps(old_profile)
write(TARGET/'source_sha256.json', hashes)
tests=read(BASE/'expected_test_cases.json')
for name in [
    'test_only_fridge_dispatches_to_depth_reuse',
    'test_depth_support_preserves_semantic_time_and_original_reference',
    *[f'test_depth_fallback_rejects_unsupported_or_unbound_observations[{x}]'
      for x in ['background','unsynchronized','unconfirmed']],
    'test_old_front_requires_current_depth_on_same_plane',
]:
    tests.append(['depth_method.tests.test_v38_fridge_continuity',name])
write(TARGET/'expected_test_cases.json', tests)
release=read(BASE/'release.json')
release.update(selected_version=new_revision,policy_revision=new_revision,
    parent_source_manifest_sha256=sha(BASE/'source_sha256.json'),
    source_manifest_sha256=sha(TARGET/'source_sha256.json'),entry_sha256=sha(TARGET/'run.py'),
    sim62_entry_sha256=sha(TARGET/'run_sim62.py'),
    expected_test_cases_sha256=sha(TARGET/'expected_test_cases.json'),expected_engineering_tests=len(tests),
    frozen_source_files=len(hashes),modified_parent_source_files=len(changed),added_parent_source_files=len(added),
    modified_parent_paths=sorted(changed),added_parent_paths=added,
    pre_native_revision='confirmed_fridge_surface_reuse_with_current_depth',
    evaluation_acceptance_basis='practical_success',
    fridge_depth_reuse_contract=dict(category='fridge', prior_complete_stopped_pair_required=True,
        requires_current_same_surface_registered_depth=True, initial_front_uses_original_stopped_pair=True,
        retained_front_requires_current_planar_support_and_existing_local_age_bound=True,
        source_times_rewritten=False, map_authority=False, original_contact_and_early_brake_checks=True))
write(TARGET/'release.json',release)
frozen = {str((BASE/'source'/n).relative_to(ROOT)):h for n,h in parent.items()}
for p in (ROOT/'classroom_scene/current_evaluation.json',
          ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v37_20261118_v1/runs/kitchen20_12/result.json',
          ROOT/'depth_method/v4_final_selection.json', BASE/'release.json', BASE/'source_sha256.json'):
    frozen[str(p.relative_to(ROOT))]=sha(p)
write(OUTPUT/'protected_before.json',frozen)
print(json.dumps(dict(source_files=len(hashes),tests=len(tests),modified_files=len(changed))))
