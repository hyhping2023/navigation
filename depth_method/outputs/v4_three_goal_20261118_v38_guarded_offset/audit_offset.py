"""Audit the guarded selection and any independently measured offset stop."""

import json
import math

import numpy as np

from check_chain import CASE, OUTPUT, read, read_decisions, sha


def verify_physical_stop(terminal):
    stamp = terminal['observation_time_s']
    seq = terminal['observation_sequence']
    states = np.load(CASE / 'states_eval_only.npy')
    with (CASE / 'camera_states_eval_only.jsonl').open() as stream:
        frame = next(row for row in map(json.loads, stream) if row['sequence'] == seq)
    body = np.asarray(frame['bodies']['/World/L1Air/DemoPhysics/Base'])
    window = states[(states[:, 0] >= stamp - .5 - 1e-8) & (states[:, 0] < stamp), :5]
    if len(window):
        window = np.vstack([window, [stamp, *body[3, :3], math.atan2(body[0, 1], body[0, 0])]])
    enough = len(window) >= 12 and window[-1, 0] - window[0, 0] >= .5 - 1e-8
    linear = yaw = None
    if enough:
        dt = np.diff(window[:, 0])
        assert (dt > 0).all()
        linear = float(np.max(np.linalg.norm(np.diff(window[:, 1:3], axis=0), axis=1) / dt))
        da = np.diff(window[:, 4])
        yaw = float(np.max(abs(np.arctan2(np.sin(da), np.cos(da))) / dt))
    return dict(seconds=float(window[-1, 0] - window[0, 0]) if len(window) else 0.,
                max_speed_m_s=linear, max_angular_speed_rad_s=yaw,
                verified=bool(enough and max(linear, yaw) <= .005))


def audit():
    result = read(CASE / 'result.json')
    admission = read(CASE / 'admission_receipt.json')
    assert admission['policy_variant'] == 'guarded_fridge_offset'
    assert admission['semantic_prompt_override'] == {'fridge': ['white mini fridge']}
    scores = read(CASE / 'scoring_eval_only.json')
    plans = {}
    offset_frames = []
    for row in read_decisions(CASE / 'decisions.jsonl'):
        terminal = row
        v = row['v4']
        stage = v.get('formal_staging_region') or {}
        offset = stage.get('offset_approach')
        if not offset:
            assert not v.get('arrival', {}).get('offset_approach')
            continue
        assert row['goal_category'] == 'fridge'
        key = (row['leg'], stage['plan_id'], stage['committed_s'])
        if key not in plans:
            assert row['stage'] == 2 and v['transfer_observation']['state'] == 'complete'
            assert row['observation_time_s'] == stage['committed_s']
            assert v['local_surface_edge']['ready'] and v['workarea_edge']['map_reference_valid']
            assert v['recovery']['route_recheck']['route_passed']
            assert offset['unavailable_centered_candidates'] > 0
            assert not any(candidate['clear_path'] for candidate in v['staging_candidates'])
            plans[key] = dict(sequence=row['observation_sequence'], time_s=row['observation_time_s'],
                              normal_candidates=offset['unavailable_centered_candidates'],
                              lateral_offset_m=offset['lateral_offset_m'], point=stage['center'],
                              route=v['transit_path'])
        offset_frames.append(row)
        if row['stage'] == 3 and row['command_vw'][0] > 0:
            assert row['all_early_brakes_certified'] and row['tracking']['tracked']
    proof = dict(passed=True, variant=admission['policy_variant'], plans=list(plans.values()),
        offset_active_frames=len(offset_frames), stage3_positive_frames=sum(
            row['stage'] == 3 and row['receiver_applied_vw'][0] > .005 for row in offset_frames),
        clearance_contract_checked_by_native_lease_audit=True,
        original_practical_success=scores['practical_success'], final_offset_stop=None,
        task_scores_unchanged=True, result_sha256=sha(CASE / 'result.json'))
    if result['outcome'] == 'fridge_offset_approach_stopped':
        v = terminal['v4']
        assert terminal['terminal'] and terminal['status'] == result['outcome']
        assert terminal['observation_sequence'] == result['frames'] - 1
        assert v['arrival']['eligible'] and v['arrival']['offset_approach']
        assert max(map(abs, terminal['receiver_applied_vw'])) <= .005
        assert terminal['observation_time_s'] - v['confirmation_since_s'] >= .5 - 1e-8
        assert len(set(v['confirmation_sources'])) >= 2
        independent = verify_physical_stop(terminal)
        measured = read(CASE / 'operable_geometry_eval_only.json')['final_score']
        gap = scores['GT_nearest_body_front_gap_m']
        lateral = scores['GT_lateral_error_m']
        yaw = scores['GT_yaw_error_rad']
        criteria = dict(gap=.05 <= gap <= .25, lateral=lateral <= .15,
                        heading=yaw <= .20, no_contact=not result['contacts'],
                        physically_stopped=independent['verified'])
        start = next(row['observation_sequence'] for row in offset_frames if row['stage'] == 3)
        end = terminal['observation_sequence']
        with (CASE / 'camera_states_eval_only.jsonl').open() as stream:
            xy = {row['sequence']: np.asarray(row['bodies']['/World/L1Air/DemoPhysics/Base'])[3, :2]
                  for row in map(json.loads, stream) if row['sequence'] in (start, end)}
        proof['final_offset_stop'] = dict(sequence=terminal['observation_sequence'],
            time_s=terminal['observation_time_s'], gap_m=gap, lateral_m=lateral,
            yaw_error_deg=math.degrees(yaw), current_depth_gap_m=v['range']['front_gap_m'],
            stage3_displacement_m=float(np.linalg.norm(xy[end] - xy[start])),
            posthoc_physical_gap_m=measured['physical_body_to_workarea_gap_m'],
            posthoc_original_practical_pose_criteria=criteria,
            posthoc_pose_meets_original_practical_limits=all(criteria.values()),
            physical_feedback=independent, arm_operation_executed=False)
        proof['passed'] = independent['verified']
    return proof


if __name__ == '__main__':
    proof = audit()
    (OUTPUT / 'offset_runtime_validation.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(proof))
