"""Read the run's latest complete observation."""
import json
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[2]
case = root / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v38_white_mini_fridge_20261118_v1/runs/kitchen20_12'
state = json.loads((out / 'status.json').read_text())
record = dict(status=state['status'])
path = case / 'progress.json'
if path.exists():
    try:
        record.update(json.loads(path.read_text()))
    except json.JSONDecodeError:
        pass
lines = case / 'decisions.jsonl'
if lines.exists() and record.get('frames'):
    count = record['frames']
    with lines.open() as stream:
        for i, line in enumerate(stream):
            if i == count - 1:
                row = json.loads(line)
                record.update(goal=row['goal_category'], tracking=row['tracking']['tracked'],
                              semantic_calls=row['actual_semantic_calls'],
                              recorded_body_pose=row['estimated_pose_se2'],
                              target_confirmed=row['target_confirmed'],
                              last_policy_status=row['status'])
                break
transfer = case / 'continuous_handovers_eval_only.json'
if transfer.exists():
    record['handovers'] = [{k: h[k] for k in ('source','target','arrival_s','dispatched')}
                           for h in json.loads(transfer.read_text())]
print(json.dumps(record, ensure_ascii=False))
