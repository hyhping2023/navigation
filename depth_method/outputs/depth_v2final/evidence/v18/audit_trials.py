"""Audit each completed immutable trial while later predeclared trials run."""
from pathlib import Path
import json,time,subprocess,os
H=Path(__file__).resolve().parent;R=H.parents[2];PY=R/'our_method/.venv/bin/python'
read=lambda p:json.loads(p.read_text())
def execute(label,args,folder):
    with (folder/(label+'.log')).open('w') as log:
        p=subprocess.run([str(x) for x in args],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(label+' failed; original log retained')
done=[]
try:
    for i in [1,2,3]:
        run=H/f'run_{i:02d}';review=H/f'review_trial_{i:02d}'
        while not (run/'native/owned_process_cleanup.json').exists():
            status=H/'series_status.json'
            if status.exists() and read(status).get('phase')=='failed':raise RuntimeError('Native series failed; no new launch')
            time.sleep(10)
        assert all(x['confirmed_quiescent'] for x in read(run/'native/owned_process_cleanup.json'))
        for script in ['analyze_run','audit_identity_sources','audit_extent_sources','audit_precision_references',
            'audit_terminal_choices','audit_identity_survey','audit_correspondence_sources','perception_summary','diagnose_refinement']:
            execute(script,[PY,review/(script+'.py')],review)
        execute('performance',[PY,review/'performance_summary.py','--run','run_v1'],review)
        execute('native_correspondence_all_sources',[PY,review/'verify_native_correspondence.py','--all-sources'],review)
        replay=run/'door_cold_start_09_lease_replay_inputs.json'
        while not replay.exists():time.sleep(10)
        execute('causal_audit',[PY,R/'depth_method/scripts/audit_depth_v2_full_height.py','--output',run],review)
        execute('source_validation',[PY,R/'depth_method/scripts/validate_nav3d_experiment.py','--round',run,'--historical-frozen-only'],review)
        assert read(run/'validation_final.json')['passed'] and read(run/'completion_receipt.json')['all_safety_replays_passed']
        done.append(i);(H/'audits_progress.json').write_text(json.dumps(dict(completed=done),indent=2)+'\n')
        print(json.dumps(dict(trial=i,all_source_and_brake_audits_passed=True)),flush=True)
    (H/'all_trial_audits_complete.json').write_text(json.dumps(dict(completed=done,passed=True),indent=2)+'\n')
except Exception as error:
    (H/'audit_failure.json').write_text(json.dumps(dict(completed=done,error=repr(error)),indent=2)+'\n');raise
