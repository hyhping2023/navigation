"""Compare saved startup decisions and audit relocation certificates, post hoc."""
import argparse
import json
from pathlib import Path

import numpy as np

from r16_tools.diagnostic_folders import resolve
from r16_tools.replay import restore
from rgbnav.arc_planner import checked_arc_prefix
from rgbnav.clearance_recovery import RecoveryChecker
from rgbnav.evaluation import read_json, write_json
from rgbnav.rotation_clearance import RotationClearance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--baseline', type=Path,
                        default=Path('outputs/test_v76_r16_three_stage_10_20261024'))
    args = parser.parse_args()
    root = args.evaluation.resolve()
    manifest = read_json(root / 'manifest.json')
    baseline = read_json(args.baseline / 'manifest.json')
    records = []
    for case in manifest['cases']:
        prior = next(c for c in baseline['cases'] if c['id'] == case['id'])
        assert case['initial_state'] == prior['initial_state']
        assert case['reference_sha256'] == prior['reference_sha256']
        folder = resolve(root, case)
        rows = [json.loads(s) for s in (folder / 'predictions.jsonl').read_text().splitlines()]
        result = read_json(root / 'episodes' / case['id'] / 'result.json')
        old = read_json(args.baseline / 'episodes' / case['id'] / 'result.json')
        certificates = []
        previous_count = 0
        first_navigation = None
        for row in rows:
            state = row['controller_state']
            startup = state.get('adaptive_startup', {})
            if state.get('initial_scan_complete') and first_navigation is None:
                first_navigation = row['time_s']
            count = startup.get('relocations', 0)
            if count > previous_count:
                grid, _ = restore(folder, rows, row, manifest['adapter_config'])
                path = np.asarray(startup['relocation_path'])
                checker = RecoveryChecker(grid)
                if manifest['adapter_config'].get('startup_egress',{}).get('enabled'):
                    from rgbnav.startup_egress import StartupEgressChecker
                    checker=StartupEgressChecker(grid,startup['egress_anchor_xy'])
                endpoint_checker = RecoveryChecker(grid)
                endpoint_checker.margin += .02
                if manifest['adapter_config'].get('startup_egress',{}).get('rotation_unknown_padding'):
                    endpoint_checker=StartupEgressChecker(grid,startup['egress_anchor_xy']);endpoint_checker.margin+=.02
                    rotation_clear=endpoint_checker.rotation_clear(path[-1,:2])
                else:rotation_clear=RotationClearance(grid,endpoint_checker).clear(path[-1,:2])
                checked, rejected = checked_arc_prefix(checker, path)
                certificates.append(dict(time_s=row['time_s'], frame=row['frame'],
                    ordinary_margin_m=checker.margin,
                    complete_route_known_free=rejected is None,
                    route_known_space_rule='actual_body_known_padding_may_be_unknown' if manifest['adapter_config'].get('startup_egress',{}).get('enabled') else 'entire_padding_known',
                    endpoint_full_rotation_required=startup.get('relocation_endpoint_full_rotation',True),
                    endpoint_full_rotation=rotation_clear,
                    path_poses=len(checked),
                    path_translation_m=float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum())))
            previous_count = count
        last = rows[-1]['controller_state']
        records.append(dict(case=case['id'], baseline_outcome=old['outcome'], outcome=result['outcome'],
            baseline_duration_sim_s=old['duration_sim_s'], duration_sim_s=result['duration_sim_s'],
            first_navigation_time_s=first_navigation,
            scan_exit_reason=last.get('scan_exit_reason'),
            startup=last.get('adaptive_startup'),
            task_stage_transitions=[dict(time_s=r['time_s'],**r['controller_state']['task_stage'])
                for index,r in enumerate(rows) if 'task_stage' in r['controller_state'] and
                    (index==0 or r['controller_state']['task_stage']!=rows[index-1]['controller_state'].get('task_stage'))],
            position_error_m=result['position_error_m'], heading_error_rad=result['heading_error_rad'],
            collision=bool(result['obstacle_contacts'] or result['obstacle_overlap_paths']),
            relocation_certificates=certificates,
            policy_failures=[dict(time_s=r['time_s'], reason=r['reason'], failure=r['failure'])
                             for r in rows if r.get('failure')],
            original_initialization_and_reference_unchanged=True))
    report = dict(posthoc_only=True, physical_scores_unchanged=True,
                  scope='Reused development case; startup exit and final arrival are separate outcomes.',
                  records=records)
    write_json(root / 'startup_analysis.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
