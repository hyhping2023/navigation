"""One immutable all-brakes replay per completed predeclared trial."""
from pathlib import Path
import json,sys,time
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path.insert(0,str(R/'depth_method/scripts'))
from audit_depth_v2_full_height import replay_completed_case
done=[]
while len(done)<3:
    for index in [1,2,3]:
        if index in done:continue
        run=H/f'run_{index:02d}'
        if not (run/'native/door_cold_start_09/result.json').exists():continue
        print(json.dumps(dict(trial=index,event='replay_started')),flush=True)
        result=replay_completed_case(run,'door_cold_start_09');assert result['passed']
        done.append(index)
        print(json.dumps(dict(trial=index,event='replay_finished',nonzero=result['nonzero_commands_by_stage'])),flush=True)
        (H/'replays_completed.json').write_text(json.dumps(dict(completed=done),indent=2)+'\n')
    status=H/'series_status.json'
    if status.exists() and json.loads(status.read_text()).get('phase')=='failed':
        raise RuntimeError('Native series failed; partial replays retained, no native retry')
    if len(done)<3:time.sleep(10)
