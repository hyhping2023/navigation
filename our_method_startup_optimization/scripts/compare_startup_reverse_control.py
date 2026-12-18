"""Compare the repeated 009 control without replacing any original score."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import read_json, sha256, write_json


def compare(enabled, disabled, case_id='task_000009_a00'):
    enabled, disabled = Path(enabled), Path(disabled)
    baseline = Path(read_json(enabled / 'manifest.json')['baseline_evaluation'])
    folders = [baseline, enabled, disabled]
    cases = [next(c for c in read_json(p / 'manifest.json')['cases'] if c['id'] == case_id) for p in folders]
    assert cases[0] == cases[1] == cases[2]
    manifests = [read_json(p / 'manifest.json') for p in folders]
    assert manifests[0]['protocol'] == manifests[1]['protocol'] == manifests[2]['protocol']
    assert not manifests[2]['adapter_config'].get('startup_reverse_reobserve', {}).get('enabled')
    states = [np.load(p / 'episodes' / case_id / 'trajectory.npz')['states'] for p in folders]
    rows = [[json.loads(s) for s in (p / 'episodes' / case_id / 'observations.jsonl').read_text().splitlines()]
            for p in folders]
    def compare_pair(left, right):
        a, b = states[left], states[right]
        count = min(len(a), len(b)); difference = np.max(abs(a[:count] - b[:count]), axis=1)
        first_state = np.flatnonzero(difference > 0.)
        first_command = first_target = None
        for x, y in zip(rows[left], rows[right]):
            p, q = x['policy_prediction'], y['policy_prediction']
            if first_command is None and any(p.get(k) != q.get(k) for k in ['command_vw', 'reason', 'failure']):
                first_command = x['time_s']
            pt, qt = p.get('target_state', {}), q.get('target_state', {})
            if first_target is None and any(pt.get(k) != qt.get(k) for k in ['center_xyz', 'observations', 'visual_last_seen_s']):
                first_target = x['time_s']
        return dict(physical_states_identical=a.shape == b.shape and np.array_equal(a, b),
            command_and_reason_traces_identical=len(rows[left]) == len(rows[right]) and first_command is None,
            first_physical_difference_s=float(a[first_state[0], 1]) if len(first_state) else None,
            first_command_or_reason_difference_s=first_command,
            first_target_observation_difference_s=first_target,
            common_physics_states=count, source_physics_state_counts=[len(a), len(b)])
    result = dict(case_id=case_id, mode='posthoc repeated-original-start comparison',
        original_case_reference_initial_state_and_protocol_identical=True,
        reverse_enabled_vs_disabled=compare_pair(1, 2), original_vs_reverse_enabled=compare_pair(0, 1),
        original_vs_disabled=compare_pair(0, 2),
        runs=[dict(evaluation=str(p.resolve()), result=read_json(p / 'episodes' / case_id / 'result.json'),
            commanded_negative_observations=sum(r['policy_prediction'].get('command_vw', [0., 0.])[0] < 0. for r in ar),
            trajectory_sha256=sha256(p / 'episodes' / case_id / 'trajectory.npz'))
            for p, ar in zip(folders, rows)],
        original_scores_rewritten=False, independent_new_tasks=0,
        interpretation='The switch comparison is one repeated development control. Original batch perception '
                       'and command timing differ; no broad claim of unchanged performance follows.')
    write_json(enabled / 'reverse_disabled_control_comparison.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enabled', type=Path, required=True)
    parser.add_argument('--disabled', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.enabled, args.disabled)
    print(json.dumps({k:v for k,v in result.items() if k != 'runs'}))


if __name__ == '__main__': main()
