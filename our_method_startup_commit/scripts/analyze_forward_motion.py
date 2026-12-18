"""Measure forward/reverse behavior from committed physics, with same-ID V7 comparison."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from rgbnav.evaluation import read_json, write_json, sha256


def episode(root, case, number):
    folder = root/'episodes'/case['id']
    result = read_json(folder/'result.json')
    states = np.load(folder/'trajectory.npz')['states']
    dt = np.diff(states[:, 1])
    # Actual simulated chassis world velocity projected onto its heading.
    q = states[:-1, 5:9]
    yaw = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
        1-2*(q[:, 2]**2+q[:, 3]**2))
    longitudinal = states[:-1, 9]*np.cos(yaw)+states[:-1, 10]*np.sin(yaw)
    moving = abs(longitudinal) > .015
    reverse = longitudinal < -.015
    signs = np.sign(longitudinal[moving])
    predictions = root/'policy_outputs'/f'episode_{number:03d}_{case["task"]["target"]["name"]}'/'predictions.jsonl'
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    commands = np.array([r['command_vw'] for r in rows])
    ordinary_reverse = [r['frame'] for r in rows if r['command_vw'][0] < -.001
        and r['reason'] not in ('startup_clearance_escape', 'search_clearance_escape')]
    last_time = states[-1, 1]
    tail = [r for r in rows if r['time_s'] >= last_time-15. and abs(r['command_vw'][0]) > .015]
    tail_sign = np.sign([r['command_vw'][0] for r in tail])
    recovery_groups = {}
    for row in rows:
        state = row['controller_state']
        if state.get('planner_info', {}).get('planner') == 'bounded_known_free_turn_then_forward_recovery':
            recovery_groups.setdefault(state['plan_id'], []).append(row)
    recoveries = []
    for plan, group in recovery_groups.items():
        completed = next((r for r in group if r['reason'] == 'clearance_normal_padding_reached'), None)
        end = completed or group[-1]
        recoveries.append(dict(plan_id=plan, start_s=group[0]['time_s'], end_s=end['time_s'],
            duration_s=end['time_s']-group[0]['time_s'], completed=completed is not None,
            negative_linear_commands=sum(r['command_vw'][0] < -.001 for r in group),
            hard_margin_m=group[0]['controller_state']['planner_info']['recovery_hard_margin_m']))
    return dict(case=case['id'], outcome=result['outcome'],
        duration_sim_s=result['duration_sim_s'], path_length_m=result['path_length_m'],
        terminal_position_error_m=result['position_error_m'],
        terminal_heading_error_rad=result['heading_error_rad'],
        physical_moving_seconds=float(dt[moving].sum()),
        physical_reverse_seconds=float(dt[reverse].sum()),
        physical_reverse_distance_m=float((-longitudinal[reverse]*dt[reverse]).sum()),
        physical_reverse_fraction=float(dt[reverse].sum()/max(1e-9, dt[moving].sum())),
        physical_translation_direction_switches=int((np.diff(signs) != 0).sum()),
        physical_moving_speed_median_m_s=float(np.median(abs(longitudinal[moving]))) if moving.any() else 0.,
        commanded_reverse_frames=int((commands[:, 0] < -.001).sum()),
        ordinary_reverse_frames=ordinary_reverse,
        bounded_turn_forward_recoveries=recoveries,
        final15s_command_direction_switches=int((np.diff(tail_sign) != 0).sum()),
        reasons=dict(Counter(r['reason'] for r in rows)))


def pooled_speeds(root, cases):
    speeds = []
    for case in cases:
        states = np.load(root/'episodes'/case['id']/'trajectory.npz')['states']
        q = states[:-1, 5:9]
        yaw = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
            1-2*(q[:, 2]**2+q[:, 3]**2))
        values = abs(states[:-1, 9]*np.cos(yaw)+states[:-1, 10]*np.sin(yaw))
        speeds.append(values[values > .015])
    values = np.concatenate(speeds)
    return float(np.median(values)) if len(values) else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('outputs/test_v76_r16_three_stage_10_20261024'))
    args = parser.parse_args()
    root, baseline = args.evaluation.resolve(), args.baseline.resolve()
    manifest, old = read_json(root/'manifest.json'), read_json(baseline/'manifest.json')
    records = []
    for i, case in enumerate(manifest['cases'], 1):
        j = next(n for n, c in enumerate(old['cases'], 1) if c['id'] == case['id'])
        prior = old['cases'][j-1]
        assert case['initial_state'] == prior['initial_state']
        assert case['reference_sha256'] == prior['reference_sha256']
        assert sha256(baseline/'index.html') == read_json(baseline/'final_completion.json')['html_sha256']
        records.append(dict(current=episode(root, case, i), baseline=episode(baseline, prior, j)))
    sources_unchanged = all(sha256(root.parents[1]/p) == h for p, h in manifest['evaluation_source_sha256'].items())
    result = dict(revision=manifest['adapter_config']['method_revision'], cases=records,
        same_initializations=True, reused_development_cases=True,
        scoring_unchanged=True, sources_unchanged=sources_unchanged,
        no_ordinary_reverse=all(not r['current']['ordinary_reverse_frames'] for r in records),
        pooled_actual_moving_speed_median_m_s=pooled_speeds(root, manifest['cases']),
        baseline_pooled_actual_moving_speed_median_m_s=pooled_speeds(baseline, manifest['cases']),
        actual_reverse_distance_m=sum(r['current']['physical_reverse_distance_m'] for r in records),
        baseline_actual_reverse_distance_m=sum(r['baseline']['physical_reverse_distance_m'] for r in records),
        completed_turn_forward_recoveries=sum(v['completed'] for r in records for v in r['current']['bounded_turn_forward_recoveries']),
        note='Physics velocity metrics include actuator braking tails; shorter routes and fewer reverse commands alone do not imply success.')
    write_json(root/'forward_motion_analysis.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
