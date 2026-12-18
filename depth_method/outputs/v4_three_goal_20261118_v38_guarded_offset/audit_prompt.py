"""Verify the used semantic configuration and summarize the fridge acquisition."""

import json

import numpy as np

from check_chain import CASE, OUTPUT, ROOT, read, read_decisions, sha
from run_sim62_three import FRIDGE_PROMPT

BASELINE_OUTPUT = OUTPUT.with_name('v4_three_goal_20261118_v38')
BASELINE_CASE = ROOT / read(BASELINE_OUTPUT / 'status.json')['case']


def target_prompts(config):
    return config['development']['stage2_navigation']['semantic_experiment']['target_prompts']


def verify_configuration():
    baseline = read(BASELINE_CASE / 'derived_config.json')
    config = read(CASE / 'derived_config.json')
    expected = target_prompts(baseline)
    current = target_prompts(config)
    assert 'fridge' not in expected
    assert current == dict(expected, fridge=[FRIDGE_PROMPT])
    assert config['perception'] == baseline['perception']
    assert config['perception']['threshold'] == .45
    observed = read(CASE / 'semantic_prompt_override.json')
    assert observed == {'category': 'fridge', 'before': ['refrigerator', 'mini fridge'],
        'after': [FRIDGE_PROMPT], 'threshold': .45, 'min_mask_pixels': 80}
    return config['development']['stage2_navigation']['semantic_experiment']


def audit():
    semantics = verify_configuration()
    result = read(CASE / 'result.json')
    rows = list(read_decisions(CASE / 'decisions.jsonl'))
    frames = [row for row in rows if row['goal_category'] == 'fridge']
    receipts = [read(path) for path in sorted((CASE / 'inference').glob('*.receipt.json'))]
    assert len(receipts) == result['semantic_calls']
    assert all(row['semantic_experiment'] == semantics for row in receipts)
    assert not list((CASE / 'inference').glob('*.error.json'))
    requests = [row for row in receipts if row['category'] == 'fridge']
    positives = [row for row in requests if row['targets']]
    first = None
    if positives:
        first = {key: positives[0][key] for key in ('sequence', 'time_s', 'targets', 'scores')}
        index = first['sequence']
        assert rows[index]['goal_category'] == 'fridge'
        rgb = CASE / 'rgb' / f'{index:06d}.png'
        assert sha(rgb) == sha(CASE / 'inference' / positives[0]['rgb_name'])
        first['rgb_sha256'] = sha(rgb)
        with np.load(CASE / 'inference' / f'{index:06d}.response.npz') as data:
            first['mask_bounds'] = []
            for mask in data['masks']:
                y, x = np.where(mask)
                first['mask_bounds'].append([int(x.min()), int(y.min()), int(x.max()), int(y.max())])
        first_ready = next((row for row in frames
            if (row['v4']['target_track'].get('latest_view') or {}).get('metric_ready')), None)
    else:
        first_ready = None
    events = [item for item in read(CASE / 'actual_runtime_validation.json')['transfer_events'] if item['leg'] == 2]
    acquisition = next((item for item in events if item['event'] == 'coarse_target_bound'), None)
    confirmed = next((row for row in frames if row.get('measured_target')), None)
    near_front = next((item for item in events if item['event'] == 'near_front_ready'), None)
    after_front = [row for row in frames if near_front is not None
                   and row['observation_sequence'] >= near_front['sequence']]
    staging_failures = [dict(time_s=row['observation_time_s'],
                             reported_candidate_count=len(row['v4']['staging_candidates']),
                             workarea_edge_current=row['v4']['workarea_edge']['valid'])
                        for row in after_front if row['status'] == 'v4_no_reachable_facing_region']
    forward = [row for row in after_front if row['command_vw'][0] > 0]
    return dict(passed=True, prompt=FRIDGE_PROMPT, threshold=.45, audited_semantic_requests=len(receipts),
                fridge_requests=len(requests), fridge_positive_responses=len(positives), first_detection=first,
                first_metric_ready_s=first_ready['observation_time_s'] if first_ready else None,
                first_committed_source=confirmed.get('measured_target') if confirmed else None,
                first_committed_observed_s=confirmed['observation_time_s'] if confirmed else None,
                coarse_target_bound=acquisition, near_front_ready=near_front,
                post_observation_forward_frames=len(forward),
                post_observation_stage3_forward_frames=sum(row['stage'] == 3 for row in forward),
                post_observation_staging_failures=staging_failures,
                terminal_recovery_attempts=frames[-1]['v4']['recovery']['attempts'] if frames else None,
                transfer_events=events)


if __name__ == '__main__':
    proof = audit()
    (OUTPUT / 'prompt_runtime_validation.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in proof.items() if key != 'transfer_events'}, ensure_ascii=False))
