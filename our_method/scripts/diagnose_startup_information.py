"""Separate evidence, native motion, and budget limits in a failed startup."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r16_tools.replay import restore
from rgbnav.curvature_map import ArcChecker, advance
from rgbnav.evaluation import read_json, sha256, write_json
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_information import body_gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--case-id', default='task_000127_a00')
    args = parser.parse_args()
    folder = args.evaluation.resolve()
    manifest = read_json(folder / 'manifest.json')
    number, case = next((i, c) for i, c in enumerate(manifest['cases'], 1) if c['id'] == args.case_id)
    source = folder / 'policy_outputs' / f'episode_{number:03d}_{case["task"]["target"]["name"]}'
    import json
    rows = [json.loads(line) for line in (source / 'predictions.jsonl').read_text().splitlines()]
    row = next(r for r in reversed(rows)
               if r.get('controller_state', {}).get('task_stage', {}).get('index') == 1
               and np.max(np.abs(r['controller_state']['safety_previous_velocity_vw'])) <= .005)
    state = row['controller_state']
    active = state['adaptive_startup']['active_observation']
    grid, pose = restore(source, rows, row, manifest['adapter_config'])
    checker = StartupEgressChecker(grid, state['adaptive_startup']['egress_anchor_xy'])
    ordinary = ArcChecker(grid)
    previous = state['safety_previous_velocity_vw']
    snapshots = [getattr(grid, name).copy() for name in grid.FIELDS]
    retreats = []
    for distance in (-.01, -.02, -.03, -.05, -.10):
        count = max(2, int(np.ceil(abs(distance) / (grid.resolution * .4))) + 1)
        poses = np.array([advance(pose, [distance, 0.], t) for t in np.linspace(0., 1., count)])
        gaps = body_gaps(checker, pose, distance)
        retreats.append(dict(distance_m=distance,
            ordinary_obstacle_and_risk_sweep=bool(ordinary.motion(pose, [distance, 0.], 1.)),
            exact_known_body_sweep=bool(checker.known_body(poses).all()),
            full_current_startup_sweep=bool(checker.motion(pose, [distance, 0.], 1.)),
            endpoint_missing_body_area_m2=sum(size for _, _, size in gaps)))
    turns = []
    for angle in (-.325, -.18, -.09, .09, .18, .325):
        safe_speeds = [float(np.sign(angle) * speed) for speed in (.06, .10, .20, .30)
                       if leased_motion_safe(checker, pose, previous, [0., np.sign(angle) * speed])]
        turns.append(dict(angle_rad=angle,
            full_current_startup_sweep=bool(checker.motion(pose, [0., angle], 1.)),
            certified_native_prefix_speeds_rad_s=safe_speeds))
    settings = manifest['adapter_config']['startup_active_observation']
    decision = active.get('last_decision', {})
    result = dict(id=case['id'], scope='Read-only decomposition on the actual final stopped C1 map; '
        'geometry checks omit action-count eligibility. This is neither a new execution nor a no-path proof.',
        time_s=row['time_s'], reason=row['reason'], source_npz_sha256=sha256(source / f'frame_{row["frame"]:06d}.npz'),
        pose_se2=pose.tolist(), retreats=retreats, turns=turns,
        budget_used={k:active.get(k) for k in ['turn_actions', 'translation_actions', 'reverse_actions',
                     'exploration_actions', 'reverse_distance_m', 'route_search_attempts', 'route_search_skips']},
        budget_limits={k:settings[k] for k in ['maximum_peek_actions', 'maximum_translation_actions',
                       'maximum_reverse_actions', 'maximum_reverse_m']},
        rejected_candidate_counts=dict(Counter(x.get('rejection', 'none') for x in decision.get('candidates', []))),
        final_blocker_polygons=decision.get('blocker_polygons', []),
        final_route=active.get('goal_route', {}), no_extra_free_space_written=True)
    assert all(np.array_equal(saved, getattr(grid, name)) for saved, name in zip(snapshots, grid.FIELDS))
    write_json(folder / f'{case["id"]}_information_diagnosis.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
