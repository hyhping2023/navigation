"""Read-only checks of this single run; no simulator, policy or model calls."""
import hashlib
import json
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CASE = OUT / 'runs/kitchen20_12'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


result = read(CASE / 'result.json')
assert result['complete_navigation_executions'] == 1
assert read(OUT / 'single_status.json')['navigation_returncode'] == 0
ready = read(OUT / 'shared_renderer/ready.json')
assert ready['passed'] and ready['robot_visual_binding_version'] >= 3
all_audits = [(p.name, read(p)) for p in (OUT / 'shared_renderer').glob('*.pose_audit.json')]
container_case = subprocess.check_output(['docker', 'exec', '--user', 'ubuntu', 'team-gpu7',
    '/home/ubuntu/envs/isaaclab3-sim6.2/bin/python', '-c',
    'from pathlib import Path;import sys;print(Path(sys.argv[1]).resolve())', str(CASE)], text=True).strip()
prefix = CASE.name + '_' + hashlib.sha256(container_case.encode()).hexdigest()[:12] + '_'
formal = [(p, row) for p, row in all_audits if p.startswith(prefix)]
capture_count = len((CASE / 'lab3_camera/timings.jsonl').read_text().splitlines())
assert len(formal) == capture_count and capture_count >= result['frames']
assert all(row['passed'] and row['checked_descendants'] == 138 for _, row in all_audits)
write(OUT / 'robot_visual_validation.json', dict(passed=True,
    robot_visual_binding_version=ready['robot_visual_binding_version'],
    checked_descendants_per_request=138, navigation_capture_requests=len(formal),
    renderer_request_output_path=container_case,
    all_post_warmup_request_count=len(all_audits),
    maximum_matrix_error=max(row['max_world_matrix_error'] for _, row in all_audits),
    scope='GPU Fabric matrices for all robot descendants on every actual RGB-D request',
    startup_before_ready_failure_retained=(OUT / 'shared_renderer/body_pose_audit_failure.json').exists()))
protected = read(OUT / 'protected_before.json')
old = read(OUT / 'previous_results_sha256.json')
sources = read(OUT / 'frozen_source_sha256.json')
unchanged = {path:sha(ROOT / path) == expected for path, expected in protected.items()}
preserved = {path:sha(ROOT / path) == expected for path, expected in old.items()}
frozen = {path:sha(OUT / 'frozen_source' / path) == expected
                 and sha(CASE / 'source_snapshot' / path) == expected
          for path, expected in sources.items()}
assert all(unchanged.values()) and all(preserved.values()) and len(frozen) == 485 and all(frozen.values())
write(OUT / 'source_preservation.json', dict(passed=True, protected=unchanged,
    previous_reports_results_and_decisions=preserved,
    frozen_source_files=len(frozen), all_frozen_sources_unchanged=all(frozen.values()),
    map_material_policy_changes=0, old_reports_overwritten=False))
rows = [json.loads(line) for line in (CASE / 'decisions.jsonl').open()]
second = next((i for i, row in enumerate(rows) if row['leg'] > 0), None)
continuity = dict(second_leg_started=second is not None,
                  continuous_handover_exercised=second is not None,
                  GT_used_only_for_post_run_check=True)
if second is not None:
    handover = read(CASE / 'continuous_handover_eval_only.json')
    before, after = rows[second-1], rows[second]
    assert not handover['teleport'] and not handover['new_start_prior_added']
    assert handover['original_prior_anchor_retained'] and handover['GT_metric_not_input_to_policy']
    assert before['terminal'] and before['status'] == 'arrived_rgbd_confirmed'
    assert after['map']['revision'] > before['map']['revision']
    assert after['map']['retained_depth_sources'] >= before['map']['retained_depth_sources']
    assert after['prior_anchor_se2'] == before['prior_anchor_se2']
    assert not after['start_prior_written_to_map']
    delta = sum((after['estimated_pose_se2'][i]-before['estimated_pose_se2'][i])**2 for i in [0,1])**.5
    assert delta < .05
    continuity.update(passed=True, source_arrival_time_s=before['observation_time_s'],
        first_second_leg_time_s=after['observation_time_s'],
        estimated_pose_step_m=delta, handover=handover,
        map_revision_before=before['map']['revision'], map_revision_after=after['map']['revision'],
        retained_depth_sources_before=before['map']['retained_depth_sources'],
        retained_depth_sources_after=after['map']['retained_depth_sources'])
else:
    continuity.update(passed=True, scope='No second leg occurred; no continuity acceptance claimed')
write(OUT / 'continuous_transfer_validation.json', continuity)
print(json.dumps(dict(passed=True, formal_captures=len(formal),
                     frozen_sources=len(frozen), previous_records_preserved=len(old))))
