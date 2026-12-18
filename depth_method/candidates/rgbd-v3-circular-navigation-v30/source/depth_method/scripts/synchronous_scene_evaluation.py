"""Current classroom adapter for the explicit single-control-loop candidate."""
import importlib.util
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from synchronous_navigation_gate import SCOPE, partition


def read(path):
    return json.loads(path.read_text())


def navigation_budget(release,cases):
    extended=release.get('selected_version') in ('rgbd-v3-circular-navigation-dev-v18','rgbd-v3-circular-navigation-dev-v19','rgbd-v3-circular-navigation-dev-v20','rgbd-v3-circular-navigation-dev-v21','rgbd-v3-circular-navigation-dev-v22','rgbd-v3-circular-navigation-dev-v23','rgbd-v3-circular-navigation-dev-v24','rgbd-v3-circular-navigation-dev-v25','rgbd-v3-circular-navigation-dev-v26','rgbd-v3-circular-navigation-dev-v27','rgbd-v3-circular-navigation-dev-v28','rgbd-v3-circular-navigation-dev-v29')
    return {c['id']:240. if extended and c.get('warmup_required') else 120. for c in cases}


def scene_input_content(scene):
    """USD anchors dependencies to the opened path, not a symlink's target."""
    return ('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n'
        '    upAxis = "Z"\n    startTimeCode = 0\n    endTimeCode = 21600\n'
        '    timeCodesPerSecond = 120\n    subLayers = [@' + str(scene.resolve()) + '@]\n)\n')


def verify_current(entry):
    selection = read(entry.ROOT / 'classroom_scene/current_evaluation.json')
    if selection['selected_scene'] != 'scanned_kitchen_v1':
        raise ValueError('Unexpected evaluation scene')
    for name, digest in selection['map_and_suite_sha256'].items():
        if entry.sha(entry.ROOT / name) != digest:
            raise ValueError('Current scene/suite drift: ' + name)
    cases_path = entry.ROOT / selection['cases']
    geometry_path = entry.ROOT / selection.get('geometry_preflight',
        str(Path(selection['map_directory']) / 'geometry_preflight.json'))
    # Scene geometry and task initial conditions have independent revisions.
    # Never silently take the old cases bundled beside the unchanged USD map.
    registered = selection['map_and_suite_sha256']
    for path in [cases_path, geometry_path]:
        name = str(path.relative_to(entry.ROOT))
        if registered.get(name) != entry.sha(path):
            raise ValueError('Unregistered current task input: ' + name)
    cases = read(cases_path)
    if cases['revision'] != selection['selected_suite']:
        raise ValueError('Selected task revision differs from its manifest')
    if len(cases['cases']) != 20 or len({c['id'] for c in cases['cases']}) != 20:
        raise ValueError('Expected 20 unique preregistered cases')
    geometry = read(geometry_path)
    if not geometry['passed'] or geometry['start_region_room_xy_m'] != cases['start_region_room_xy_m']:
        raise ValueError('Scene setup geometry has not passed')
    if 'setup_preflight' in selection:
        preflight = read(entry.ROOT / selection['setup_preflight'])
        if (not preflight.get('passed') or preflight.get('case_count') != len(cases['cases']) or
            preflight.get('cases_sha256') != entry.sha(cases_path) or
            preflight.get('suite_revision') != cases['revision'] or
            preflight.get('scene_sha256') != entry.sha(entry.ROOT / selection['scene_usd']) or
            {c['id'] for c in preflight.get('cases', [])} != {c['id'] for c in cases['cases']} or
            any(not c.get('passed') or not c.get('support_verified') or c.get('environment_overlap_hits')
                for c in preflight.get('cases', []))):
            raise ValueError('Current start condition lacks matching native setup checks')
    return selection, cases


def prepare(entry, output, case_id=None):
    release, hashes = entry.verify()
    selection, cases = verify_current(entry)
    selected = cases['cases'] if case_id is None else [c for c in cases['cases'] if c['id'] == case_id]
    if not selected:
        raise ValueError('Case is not in the current kitchen20 suite: ' + str(case_id))
    output = output.resolve()
    for protected in [entry.RELEASE, entry.D / 'outputs/depth_v2final', entry.ROOT / selection['map_directory'],
                      (entry.ROOT / selection['cases']).parent]:
        if protected.resolve() in [output, *output.parents]:
            raise ValueError('Cannot overwrite frozen evidence or current map')
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(entry.RELEASE / 'source', output / 'frozen_source', symlinks=True)
    entry.write(output / 'frozen_source_sha256.json', hashes)
    entry.write(output / 'setup_manifest.json', dict(cases, cases=selected))
    # Frozen launcher reads a fixed scene input path. A per-run workspace
    # supplies that input without patching any of the 348 frozen source files.
    overlay = output / 'input_workspace'
    overlay.mkdir()
    for name in ['our_method', 'classroom_scene', 'legacy_navigation', 'exports']:
        (overlay / name).symlink_to(entry.ROOT / name, target_is_directory=True)
    (overlay / 'depth_method/scenes').mkdir(parents=True)
    (overlay / 'depth_method/scenes/classroom_femto_nav.usda').write_text(scene_input_content(Path(cases['scene'])))
    for name in ['assets', 'config']:
        (overlay / 'depth_method' / name).symlink_to(entry.D / name, target_is_directory=True)
    entry.write(output / 'scene_input_override.json', dict(
        frozen_launcher_relative_input='depth_method/scenes/classroom_femto_nav.usda',
        resolved_scene=cases['scene'], workspace=str(overlay), policy_sources_modified=0,
        input_layer_kind='absolute_sublayer_wrapper',
        applies_to='setup/evaluator scene input only; no scene geometry passed to policy'))
    entry.write(output / 'current_scene_selection.json', selection)
    experiment = dict(selected_version='rgbd-v2final', revision=release['policy_revision'], config=entry.PROFILE,
        evaluation_suite=cases['revision'], selected_scene=selection['selected_scene'],
        cases=[c['id'] for c in selected], native_seconds_limit=max(navigation_budget(release,selected).values()), validation_scope=SCOPE,
        release_manifest_sha256=entry.sha(entry.RELEASE / 'release.json'), source_files=len(hashes),
        current_scene_selection_sha256=entry.sha(entry.ROOT / 'classroom_scene/current_evaluation.json'),
        inference_pauses_simulation=True, real_time_accepted=False, navigation_acceptance=False,
        automatic_retry=False, prepared_only=True, native_actuation_started=False)
    if release.get('selected_version') in ('rgbd-v3-circular-navigation-dev-v18','rgbd-v3-circular-navigation-dev-v19','rgbd-v3-circular-navigation-dev-v20','rgbd-v3-circular-navigation-dev-v21','rgbd-v3-circular-navigation-dev-v22','rgbd-v3-circular-navigation-dev-v23','rgbd-v3-circular-navigation-dev-v24','rgbd-v3-circular-navigation-dev-v25','rgbd-v3-circular-navigation-dev-v26','rgbd-v3-circular-navigation-dev-v27','rgbd-v3-circular-navigation-dev-v28','rgbd-v3-circular-navigation-dev-v29'):
        experiment.update(native_case_seconds_limits=navigation_budget(release,selected),
            budget_condition='multi_goal_120_seconds_per_target_v18',original_budget_checkpoint_s=120.,
            extended_budget_user_authorized=True)
    entry.write(output / 'experiment.json', experiment)
    entry.write(output / 'engineering_gate_required.json', dict(status='not_run', scope=SCOPE,
        all_checks_passed=False, release_manifest_sha256=experiment['release_manifest_sha256'],
        source_sha256=hashes, current_scene_setup_checks_do_not_replace_engineering_gate=True))
    return dict(prepared=str(output), cases=len(selected), selected_scene=selection['selected_scene'],
        model_calls=0, native_actuation_started=False, real_time_accepted=False)


def native(entry, output, gate_path, gpu, semantic_gpu):
    release, hashes = entry.verify()
    selection, cases = verify_current(entry)
    output = output.resolve()
    experiment = read(output / 'experiment.json')
    selected_cases=[c for c in cases['cases'] if c['id'] in experiment['cases']]
    budgets=navigation_budget(release,selected_cases)
    if gate_path is None:
        raise ValueError('Matching synchronous navigation checks required; no model or motion started')
    gate = read(gate_path)
    xml=gate_path.parent/'engineering_tests.xml'
    expected=read(entry.RELEASE/'expected_test_cases.json')
    if (gate.get('scope') != SCOPE or gate.get('functional_gate_passed') is not True or
        gate.get('synchronous_checks_passed') is not True or gate.get('real_time_accepted') is not False or
        gate.get('independent_control_used_by_candidate') is not False or
        gate.get('release_manifest_sha256') != entry.sha(entry.RELEASE / 'release.json') or
        gate.get('source_sha256') != hashes or not xml.is_file() or
        gate.get('engineering_xml_sha256') != entry.sha(xml) or
        gate.get('expected_test_cases_sha256') != entry.sha(entry.RELEASE/'expected_test_cases.json')):
        raise ValueError('Matching synchronous navigation checks not passed; no model or motion started')
    recomputed=partition(ET.parse(xml).getroot(),gate['pytest_returncode'],expected)
    if any(gate.get(k)!=v for k,v in recomputed.items()):
        raise ValueError('Gate differs from the complete original test XML')
    if (experiment.get('release_manifest_sha256') != entry.sha(entry.RELEASE / 'release.json') or
        experiment.get('current_scene_selection_sha256') != entry.sha(entry.ROOT / 'classroom_scene/current_evaluation.json') or
        experiment.get('revision') != release['policy_revision'] or experiment.get('config') != entry.PROFILE or
        experiment.get('validation_scope') != SCOPE or experiment.get('native_seconds_limit') != max(budgets.values()) or
        experiment.get('evaluation_suite') != cases['revision'] or experiment.get('selected_scene') != selection['selected_scene']):
        raise ValueError('Prepared experiment inputs changed')
    if release.get('selected_version') in ('rgbd-v3-circular-navigation-dev-v18','rgbd-v3-circular-navigation-dev-v19','rgbd-v3-circular-navigation-dev-v20','rgbd-v3-circular-navigation-dev-v21','rgbd-v3-circular-navigation-dev-v22','rgbd-v3-circular-navigation-dev-v23','rgbd-v3-circular-navigation-dev-v24','rgbd-v3-circular-navigation-dev-v25','rgbd-v3-circular-navigation-dev-v26','rgbd-v3-circular-navigation-dev-v27','rgbd-v3-circular-navigation-dev-v28','rgbd-v3-circular-navigation-dev-v29') and (
            experiment.get('native_case_seconds_limits')!=budgets or
            experiment.get('budget_condition')!='multi_goal_120_seconds_per_target_v18' or
            experiment.get('extended_budget_user_authorized') is not True):
        raise ValueError('Multi-goal budget condition changed')
    expected = dict(cases, cases=[next(c for c in cases['cases'] if c['id'] == name) for name in experiment['cases']])
    if read(output / 'setup_manifest.json') != expected:
        raise ValueError('Current case conditions changed')
    if read(output / 'frozen_source_sha256.json') != hashes or any(
        entry.sha(output / 'frozen_source' / name) != digest for name, digest in hashes.items()):
        raise ValueError('Prepared frozen source changed')
    override = read(output / 'scene_input_override.json')
    overlay = output / 'input_workspace'
    input_layer=overlay / 'depth_method/scenes/classroom_femto_nav.usda'
    if (override['workspace'] != str(overlay) or override['resolved_scene'] != cases['scene'] or
        override.get('input_layer_kind') != 'absolute_sublayer_wrapper' or input_layer.is_symlink() or
        input_layer.read_text() != scene_input_content(Path(cases['scene']))):
        raise ValueError('Per-run scene override changed')
    for name in ['our_method', 'classroom_scene', 'legacy_navigation', 'exports']:
        if (overlay / name).resolve() != (entry.ROOT / name).resolve():
            raise ValueError('Workspace asset alias changed: ' + name)
    for name in ['assets', 'config']:
        if (overlay / 'depth_method' / name).resolve() != (entry.D / name).resolve():
            raise ValueError('Workspace depth alias changed: ' + name)
    entry.write(output / 'engineering_gate.json', gate)
    shutil.copy2(xml,output/'engineering_tests.xml')
    experiment.update(engineering_gate_sha256=entry.sha(output/'engineering_gate.json'),
        engineering_xml_sha256=entry.sha(output/'engineering_tests.xml'),
        independent_control_process=False,execution_clock='synchronous_simulation',
        required_synchronous_checks_passed=True,all_engineering_checks_passed=gate['all_checks_passed'])
    entry.write(output/'experiment.json',experiment)
    path = entry.RELEASE / 'source/depth_method/scripts/run_nav3d_development.py'
    spec = importlib.util.spec_from_file_location('frozen_current_scene_runner', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = overlay
    module.PYTHON = entry.ROOT / 'our_method/.venv/bin/python'
    module.native(output, [gpu], semantic_gpu)
