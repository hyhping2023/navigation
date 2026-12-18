"""Wait for the existing actual-case audits, then build and verify reports.

No navigation, model requests, publication, or goal-status mutation is performed.
"""
import json
import os
from pathlib import Path
import subprocess
import time

O = Path(__file__).resolve().parent
R = O.parents[2]
P = R / 'our_method/.venv/bin/python'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')


def status(state, **extra):
    value = dict(status=state, **extra)
    p = O / 'final_reports_status.json'
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(p)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def run(label, command):
    status('running', step=label)
    with (O / (label + '.log')).open('w') as log:
        result = subprocess.run(command, cwd=R, env=ENV, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        status('failed', step=label, returncode=result.returncode)
        raise SystemExit(result.returncode)


status('waiting_for_existing_continuous_artifacts')
while True:
    p = O / 'continuous_artifacts_status.json'
    try:
        value = json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        value = {}
    jobs = value.get('jobs', {})
    if len(jobs) == 4 and all(job.get('returncode') is not None for job in jobs.values()):
        if any(job['returncode'] != 0 for job in jobs.values()):
            status('failed_existing_artifact_audit', artifact_status=value)
            raise SystemExit(1)
        break
    time.sleep(10)

run('final_continuous_report_build', [str(P), str(O/'build_continuous_report.py')])
run('final_continuous_browser', ['node', str(O/'validate_continuous_report.js'), str(O/'continuous.html')])
run('final_ledger', [str(P), str(O/'update_goal_checkpoint.py')])
run('final_goal_report_build', [str(P), str(O/'build_goal_report.py')])
run('final_goal_browser', ['node', str(O/'validate_goal_report.js')])
run('final_prepublication_audit', [str(P), str(O/'audit_goal_completion.py')])
status('reports_verified_pending_visual_review_and_publication', publication_performed=False)
