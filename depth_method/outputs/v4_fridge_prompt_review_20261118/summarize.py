"""Summarize correct masks, nearby crop behavior and off-screen false positives."""

from collections import Counter
from itertools import combinations
import json

from replay_prompts import OUTPUT, PROMPTS, REFINEMENT_PROMPTS, inputs


def load_results():
    key_for = lambda row: (row['revision'], row['sequence'])
    expected = {(r['revision'], r['sequence']) for r in inputs()}
    batches = []
    for prefix in ('shard', 'refine'):
        rows = [json.loads(line) for path in OUTPUT.glob(f'{prefix}_*.jsonl') for line in path.read_text().splitlines()]
        keys = {key_for(row) for row in rows}
        assert keys == expected and len(keys) == len(rows) == 283
        batches.append(sorted(rows, key=key_for))
    for original, refined in zip(*batches):
        assert key_for(original) == key_for(refined)
        assert original['rgb'] == refined['rgb'] and original['box'] == refined['box']
        assert set(original['prompts']) == set(PROMPTS) and set(refined['prompts']) == set(REFINEMENT_PROMPTS)
        original['prompts'].update(refined['prompts'])
    return batches[0]


def score(rows, prompts, archived=False):
    groups = {}
    for row in rows:
        key = f'v{row["revision"]}_{row["label"]}'
        group = groups.setdefault(key, dict(total=0, correct=[], other=[], correct_with_other=[]))
        group['total'] += 1
        detections = row['archived'] if archived else [det for p in prompts for det in row['prompts'][p]]
        correct = any(det['correct'] for det in detections)
        other = any(not det['correct'] for det in detections)
        if correct:
            group['correct'].append(row['sequence'])
        if other:
            group['other'].append(row['sequence'])
        if correct and other:
            group['correct_with_other'].append(row['sequence'])
    return groups


def compare_baseline(rows):
    # Prompt deduplication can change the number of masks but should preserve
    # whether there is any target and whether it matches the fridge.
    output = []
    for row in rows:
        current = row['prompts'][PROMPTS[0]] + row['prompts'][PROMPTS[1]]
        archived = row['archived']
        if (bool(current), any(x['correct'] for x in current)) != (bool(archived), any(x['correct'] for x in archived)):
            output.append(dict(revision=row['revision'], sequence=row['sequence'],
                               replay=current, archive=archived))
    return output


if __name__ == '__main__':
    rows = load_results()
    baseline = score(rows, PROMPTS[:2], archived=True)
    tested_prompts = PROMPTS + REFINEMENT_PROMPTS
    singles = {p: score(rows, [p]) for p in tested_prompts}
    pairs = [{"prompts": pair, "groups": score(rows, pair)} for pair in combinations(tested_prompts, 2)]
    comparison = compare_baseline(rows)
    receipt = dict(scope='Same two archived runs in the same simulated room', image_requests=len(rows),
                   text_prompt_calls=len(rows) * len(tested_prompts), threshold=.45, min_mask_pixels=80,
                   model_inputs='Archived RGB and the tested text prompt',
                   scene_geometry_used_for_model=False,
                   scoring='RGB camera projection of frozen fridge bounds, checked after inference. '
                           'At least 75% of mask pixels inside the reference rectangle, covering at least 35% of its area.',
                   frame_counts=dict(Counter(f'v{r["revision"]}_{r["label"]}' for r in rows)),
                   archived_baseline_prompts=PROMPTS[:2], archived_baseline=baseline,
                   replayed_baseline=score(rows, PROMPTS[:2]), baseline_frame_differences=comparison,
                   single_prompts=singles, prompt_pairs=pairs, new_navigation_runs=0)
    (OUTPUT / 'summary.json').write_text(json.dumps(receipt, indent=2) + '\n')
    columns = ('v38_full', 'v38_cropped', 'v37_full', 'v37_cropped', 'v38_outside', 'v37_outside')
    print('prompt /', ' / '.join(columns))
    for prompt, groups in [('archived baseline', baseline), *singles.items()]:
        vals = [len(groups[key]['other' if key.endswith('_outside') else 'correct']) for key in columns]
        print(f'{prompt:28}', *vals)
    print(f'{len(comparison)} frame-level baseline differences')
