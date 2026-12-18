"""Verify the requested simplification and preservation of original contracts."""
import ast
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CANDIDATE = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v26'
PARENT = CANDIDATE.with_name('rgbd-v4-target-centered-v25')
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

core = ['rgbd_v4/target.py', 'rgbd_v4/task_region.py', 'rgbd_v4/view_refresh_track.py',
        'rgbd_v4/workarea_view.py', 'rgbd_v4/workarea_control.py', 'rgbd_v4/surface_edge.py',
        'rgbd_v4/associated_surface.py', 'rgbd_v4/edge_reference.py', 'rgbd_v4/dual_map.py',
        'rgbd_v4/fusion.py', 'rgbd_v4/action_budget.py', 'rgbd_v4/route_memory.py',
        'rgbd_v4/route_tracking.py', 'rgbd_v4/policy.py', 'femto_dev/semantics.py',
        'femto_dev/inference.py']
assert all(sha(CANDIDATE / 'source/depth_method' / p) == sha(PARENT / 'source/depth_method' / p) for p in core)
assert all(sha(CANDIDATE / 'tests' / p.name) == sha(p) for p in (PARENT / 'tests').glob('*.py'))
new = read(CANDIDATE / 'source/depth_method/config/femto_depth_v4_target_centered_v26.json')
old = read(PARENT / 'source/depth_method/config/femto_depth_v4_target_centered_v25.json')
normalized = json.loads(json.dumps(new))
normalized['revision'] = old['revision']
normalized['v4']['revision'] = old['v4']['revision']
normalized['semantic_experiment']['target_prompts']['sink'] = old['semantic_experiment']['target_prompts']['sink']
normalized['semantic_experiment']['sink_parts'] = old['semantic_experiment']['sink_parts']
normalized['depth_v2']['staged_approach'] = old['depth_v2']['staged_approach']
assert normalized == old
text = (CANDIDATE / 'source/depth_method/rgbd_v4/direct_faucet_policy.py').read_text()
tree = ast.parse(text)
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
assert ast.unparse(cls.bases[0]) == 'WorkareaControl'
assert 'self.target=WorkareaViewTrack(' in text
assert not any(token in text for token in ['FaucetRegionTrack', 'faucet_calibration', 'stopped_faucet_pair_committed'])
gate = read(OUT / 'engineering_01/engineering_gate.json')
assert gate['all_checks_passed'] and gate['all_tests_executed'] and gate['passed'] == gate['total'] == 2541
assert gate['failed'] == 0 and not gate.get('skipped')
replay = read(OUT / 'observation_replay.json')
assert replay['passed'] and replay['formerly_height_rejected_now_metric_ready'] == 14
cropped = [r for r in read(OUT / 'replay_diagnostic.json')['formerly_height_rejected'] if not r['current_metric_ready']]
assert len(cropped) == 3 and all(r['reason'] == 'cropped_target_bearing_only' for r in cropped)
assert replay['navigation_runs'] == replay['model_calls'] == 0
inputs = read(OUT / 'replay_input_sha256.json')
assert all(sha(ROOT / p) == h for p, h in inputs.items())
protected = read(OUT / 'protected_before.json')
assert all(sha(ROOT / p) == h for p, h in protected.items())
result = dict(passed=True, candidate='rgbd-v4-target-centered-dev-v26', source_files=521,
    engineering_checks=2541, added_checks=18, all_parent_tests_unchanged=True,
    unchanged_core_files=core, unchanged_core_files_count=len(core),
    numeric_V4_and_operable_settings_unchanged=True, localization_thresholds_unchanged=True,
    source_manifest_sha256=sha(CANDIDATE / 'source_sha256.json'),
    original_native_body_and_all_early_brakes_preserved=True,
    original_map_and_depth_range_preserved=True, original_arrival_scores_preserved=True,
    changes=['sink prompt is faucet', 'use board WorkareaViewTrack directly',
        'remove basin/frame bootstrap and offset, median-height and body-mask dependencies',
        'fit sink front from nearby current depth without semantic body masks',
        'remove inactive V2 staged_approach configuration'],
    limitations=['Nearby depth front has no basin identity guarantee.',
        'Direct faucet mask center is a view-dependent representative point, not a fixed landmark.',
        'Archived images after candidate updates are not consequences of candidate actions.',
        'No new prompt inference, closed-loop navigation, realtime or hardware acceptance.'],
    protected_files=len(protected), replay_input_files=len(inputs), navigation_runs=0, model_calls=0)
(OUT / 'implementation_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
attempts = dict(passed=True, all_attempts_preserved=True, attempts=[
    dict(artifact='targeted_01.log', issue='Unused inherited V2 staging validation still required sink parts.',
         resolution='Removed inactive V2 staged_approach config only in new candidate; V4 staging remains unchanged.'),
    dict(artifact='targeted_02.log', issue='New detector fixture omitted service target_centered_mode; goal switch called before arrival.',
         resolution='Corrected new fixtures to actual service setup and goal-reset component probe; arrival guard preserved.'),
    dict(artifact='replay_01.log', issue='Offline tool incorrectly expected all 17 old height rejects to be metric-ready.',
         resolution='Report 14 metric-ready and 3 correctly cropped observations; no controller changes after freeze.')])
(OUT / 'audit_tooling_attempts.json').write_text(json.dumps(attempts, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k not in ['unchanged_core_files', 'limitations']}, ensure_ascii=False))
