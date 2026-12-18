"""Compare the actual native goal transitions and scoring to the planned chain."""
import hashlib
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[2]
DESTINATION = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_white_mini_fridge_20261118_v1'
CASE = DESTINATION / 'runs/kitchen20_12'
sys.path.insert(0, str(CASE / 'source_snapshot/depth_method'))
from rgbd_v4.navigation_diagnostics import read_decisions

read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def check_transfer(event, rows, captures, config):
    sequence = event['sequence']
    before = rows[sequence]
    after = rows[sequence + 1] if sequence + 1 < len(rows) else None
    if not event['dispatched']:
        return dict(event=event, attempted=True, dispatched=False)
    assert after is not None
    previous_xy = np.asarray(before['estimated_pose_se2'][:2])
    next_xy = np.asarray(after['estimated_pose_se2'][:2])
    physical = lambda r: np.asarray(r['bodies']['/World/L1Air/DemoPhysics/Base'])[3, :2]
    step = float(np.linalg.norm(physical(captures[sequence+1]) - physical(captures[sequence])))
    command = after['command_vw']
    v4 = after['v4']
    counts = [r['map'].get('retained_depth_sources', r['map'].get('source_count')) for r in (before, after)]
    checks = dict(
        correct_goal_order=[before['goal_category'], after['goal_category']] == [event['source'], event['target']],
        arrival_trigger=before['terminal'] and before['status'] == 'arrived_rgbd_confirmed',
        consecutive_sequence=after['observation_sequence'] == before['observation_sequence'] + 1,
        continuous_clock=abs(after['observation_time_s'] - before['observation_time_s'] - .1) < 1e-8,
        estimate_continuity=float(np.linalg.norm(next_xy - previous_xy)) < 1e-6,
        a_single_physical_session=step <= .005 and not event['teleport'] and not event['new_start_prior_added'],
        rolling_start_prior_unchanged=before['prior_anchor_se2'] == after['prior_anchor_se2'],
        same_graph_frame=before['slam']['map_from_odom'] == after['slam']['map_from_odom'],
        retained_depth_history=all(x is not None for x in counts) and counts[1] >= counts[0],
        fresh_epoch=before['epoch'] != after['epoch'],
        original_brakes=not any(command) or bool(after['all_early_brakes_certified'] and after['tracking']['tracked']
            and after['stage'] == 3 and v4['phase'] == 'exit' and v4['exit_authorized']
            and isinstance(v4['trajectory_id'], str) and len(v4['trajectory_id']) == 64 and 0 <= v4['exit_remaining_m'] <= .8),
        stopped_feedback=max(abs(x) for r in (before, after) for x in r['receiver_applied_vw']) <= .005,
        configured_maximum_exit_m=config['development']['stage2_navigation']['v3']['maximum_exit_distance_m'] == .8,
    )
    return dict(source=event['source'], target=event['target'], dispatched=True,
                arrival_s=before['observation_time_s'], next_goal_s=after['observation_time_s'],
                physical_xy_step_m=step, depth_history_source_counts=counts,
                checks=checks, passed=all(checks.values()))


def review_relocalization(rows):
    first = max(i for i, row in enumerate(rows) if row['tracking']['tracked']) + 1
    last_good = rows[first - 1]
    lost = rows[first:]
    failure = lost[0]
    stamp = failure['observation_time_s']
    sequence = failure['observation_sequence']
    attempts = [row['slam']['v3_stopped_depth_recovery'] for row in lost
                if row['slam']['v3_stopped_depth_recovery'].get('observation_time_s') == row['observation_time_s']]
    stopped = next(row for row in lost if not any(row['receiver_applied_vw']))
    depth = np.load(CASE / 'depth_f32' / f'{sequence:06d}.npy')
    semantics = [json.loads(line) for line in (OUTPUT / 'semantics.log').read_text().splitlines()
                 if line.startswith('{')]
    requests = [item for item in semantics if item.get('category') == rows[0]['goal_category']
                and rows[0]['observation_sequence'] <= item['sequence'] <= rows[-1]['observation_sequence']]
    assert len(requests) == rows[-1]['actual_semantic_calls'] - rows[0]['actual_semantic_calls']
    return dict(last_tracking_s=last_good['observation_time_s'],
                sequence=sequence, first_tracking_rejection_s=stamp,
                first_tracking_rejection=failure['tracking']['reason'],
                depth_registration_at_rejection=failure['slam']['v3_depth_motion'],
                finite_positive_raw_depth_pixels=int(np.count_nonzero(np.isfinite(depth) & (depth > 0))),
                zero_command_for_remainder=all(not any(row['command_vw']) for row in lost),
                stopped_feedback_s=stopped['observation_time_s'],
                recovery_attempts=attempts, untracked_frames=sum(not row['tracking']['tracked'] for row in lost),
                semantic_requests=len(requests), requests_with_target_mask=sum(item['targets'] > 0 for item in requests),
                confirmed_target=any(row['v4']['target_track']['identity_locked'] for row in rows))


def main():
    result = read(CASE / 'result.json')
    cfg = read(CASE / 'derived_config.json')
    scores = read(CASE / 'scoring_eval_only.json')
    runtime = read(CASE / 'actual_runtime_validation.json')
    rows = list(read_decisions(CASE / 'decisions.jsonl'))
    with (CASE / 'camera_states_eval_only.jsonl').open() as stream:
        captures = list(map(json.loads, stream))
    order = ['board', 'sink', 'fridge']
    assert result['planned_goal_sequence'] == scores['planned_goal_sequence'] == order
    assert result['native_startup_executions'] == result['complete_navigation_executions'] == 1
    assert result['GT_pose_or_scene_geometry_input_to_policy'] is False
    assert len(rows) == len(captures) == result['frames']
    completed = [r['category'] for r in runtime['arrivals']]
    dispatched = [rows[0]['goal_category']]
    transitions = [check_transfer(event, rows, captures, cfg) for event in result['handovers']]
    dispatched.extend(t['target'] for t in transitions if t['dispatched'])
    assert [r['goal_category'] for i, r in enumerate(rows)
            if not i or rows[i-1]['goal_category'] != r['goal_category']] == dispatched
    assert dispatched == order[:len(dispatched)] and completed == order[:len(completed)]
    assert len(result['handovers']) <= 2
    handover_checks = [t['passed'] for t in transitions if t['dispatched']]
    prior_scores = {r['category']: r['evaluation'] for r in result['leg_results']}
    practical = {goal: prior_scores.get(goal, {}).get('practical_success') for goal in order[:-1]}
    practical['fridge'] = scores['final_leg_practical_success'] if 'fridge' in dispatched else None
    expected_pass = completed == order and all(practical.values()) and not result['contacts']
    assert scores['practical_success'] == expected_pass
    budget = result['handovers'][-1]['deadline_s'] if len(dispatched) == 3 else 240
    assert result['sim_seconds'] <= budget + 1e-8
    if len(dispatched) == 3:
        assert abs(budget - result['handovers'][-1]['arrival_s'] - 120) < 1e-8
    transfers_ok = all(handover_checks)
    metrics = {}
    for arrived in runtime['arrivals']:
        physical = arrived['independent_unchanged_station_geometry']
        cat = arrived['category']
        scoring = scores if cat == 'fridge' else prior_scores[cat]
        metrics[cat] = dict(sequence=arrived['sequence'], time_s=arrived['time_s'],
            gap_m=physical['physical_body_to_workarea_gap_m'],
            front_yaw_deg=math.degrees(physical['independent_front_yaw_error_rad']),
            lateral_m=scoring['GT_lateral_error_m'],
            practical_success=practical[cat])
    terminal = rows[-1]
    target_trace = [r for r in rows if r['goal_category'] == dispatched[-1]]
    checkpoint = next((ev for ev in runtime['transfer_events']
                      if ev['leg'] == 2 and ev['event'] == 'near_front_ready'), None)
    trace = dict(category=terminal['goal_category'], terminal_status=terminal['status'],
        began_s=target_trace[0]['observation_time_s'], first_nonexit_stage2_s=next(
            (r['observation_time_s'] for r in target_trace if r['stage']==2), None),
        first_metric_target_s=next((r['observation_time_s'] for r in target_trace if r.get('measured_target')), None),
        checkpoint=checkpoint,
        last_transfer_state=terminal['v4']['transfer_observation']['state'],
        last_transfer_events=terminal['v4']['transfer_observation']['events'],
        stage_counts={str(stage):sum(r['stage']==stage for r in target_trace) for stage in (1,2,3)},
        status_counts=dict(Counter(r['status'] for r in target_trace)))
    if terminal['status'] == 'nav3d_relocalization_failed':
        trace['relocalization_review'] = review_relocalization(target_trace)
    first_view = OUTPUT / 'fridge_observation_review.json'
    if first_view.exists():
        view = read(first_view)
        start = view['sequence']
        assert sha(CASE/'rgb'/f'{start:06d}.png') == view['rgb_sha256']
        relevant = [r for r in target_trace if r['observation_sequence'] >= start and
                    r['v4']['transfer_observation']['state'] in ('observe', 'front')]
        association = Counter()
        for row in relevant:
            source = row['v4']['target_track']['association']
            if source.get('sequence', -1) >= start:
                association[source.get('reason', 'accepted')] += 1
        trace['first_fridge_observation'] = view
        trace['post_checkpoint_association_frames'] = dict(association)
    receipt = dict(passed=transfers_ok, acceptance_basis='practical_success', task_passed=bool(expected_pass),
        planned=order, dispatched=dispatched, arrived=completed, arrivals=metrics, per_goal_practical=practical,
        original_strict_success=scores['strict_success'], transfers=transitions,
        result_sha256=sha(CASE / 'result.json'), scoring_sha256=sha(CASE / 'scoring_eval_only.json'),
        final_goal_trace=trace)
    (OUTPUT / 'chain_validation.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:receipt[k] for k in ('passed','task_passed','dispatched','arrived','arrivals','per_goal_practical')}))
    if not transfers_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
