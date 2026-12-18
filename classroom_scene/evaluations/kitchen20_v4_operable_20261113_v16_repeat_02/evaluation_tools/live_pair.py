"""Read actual repetition progress without changing the running navigation."""
from pathlib import Path
import json

primary = Path(__file__).resolve().parents[1]
for index in (1, 2):
    out = primary.with_name(primary.name + f'_repeat_{index:02d}')
    native = out / 'runs/kitchen20_12/native/kitchen20_12'
    state = {'repetition': index}
    progress = native / 'progress.json'
    if progress.exists():
        try:
            state.update(json.loads(progress.read_text()))
        except json.JSONDecodeError:
            state['progress_write_pending'] = True
    decisions = native / 'decisions.jsonl'
    if decisions.exists() and decisions.stat().st_size:
        with decisions.open('rb') as stream:
            stream.seek(max(0, decisions.stat().st_size - 1_000_000))
            lines = stream.read().splitlines()
        for line in reversed(lines):
            try:
                row = json.loads(line)
                state.update(time_s=row['observation_time_s'], leg=row['leg'],
                    last_status=row['status'], command=row['command_vw'],
                    tracked=row['tracking']['tracked'],
                    recoveries=row['v4'].get('recovery', {}).get('attempt'),
                    target=bool(row['v4'].get('task_region', {}).get('region_locked')))
                break
            except (json.JSONDecodeError, KeyError):
                continue
    for name in ('post_run_steps.json', 'delivery_receipt.json'):
        path = out / name
        if path.exists():
            state[name] = json.loads(path.read_text())
    print(json.dumps(state, ensure_ascii=False))
