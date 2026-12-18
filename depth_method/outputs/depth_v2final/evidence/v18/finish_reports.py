"""Render only after every actual trial and independent audit completes."""
from pathlib import Path
import json,time,subprocess,os,hashlib,shutil
H=Path(__file__).resolve().parent;R=H.parents[2];PY=R/'our_method/.venv/bin/python'
read=lambda p:json.loads(p.read_text())
def state(phase,**kw):(H/'report_status.json').write_text(json.dumps(dict(phase=phase,**kw),indent=2)+'\n')
try:
    state('waiting_for_three_original_trials_and_audits');deadline=time.monotonic()+26000
    while not (H/'all_trial_audits_complete.json').exists():
        if (H/'audit_failure.json').exists():raise RuntimeError(read(H/'audit_failure.json'))
        if (H/'series_status.json').exists() and read(H/'series_status.json').get('phase')=='failed':raise RuntimeError(read(H/'series_status.json'))
        if time.monotonic()>deadline:raise TimeoutError('No three-trial audit completion; do not create a success report')
        time.sleep(10)
    assert read(H/'native_series_complete.json')['completed']==3
    sourcehash={}
    for source in (R/'depth_method/scripts').glob('*.py'):
        if source.name.startswith('report_depth_v2') or source.name in ['add_ray_obstacle_overlay.py','fix_cloud_view_orientation.py','build_depth_v2_full36_embedded.py']:
            dest=H/'report_source_snapshot'/source.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(source,dest)
            sourcehash[str(source.relative_to(R))]=hashlib.sha256(source.read_bytes()).hexdigest()
    (H/'report_source_sha256.json').write_text(json.dumps(sourcehash,indent=2)+'\n')
    state('rendering_three_fresh_trials_one_case')
    with (H/'build_stability_report.log').open('w') as log:
        subprocess.run([str(PY),str(H/'build_stability_report.py')],cwd=R,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
    assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==v for p,v in sourcehash.items())
    state('browser_review')
    with (H/'browser_review.log').open('w') as log:
        subprocess.run(['node',str(H/'browser_review.cjs')],stdout=log,stderr=subprocess.STDOUT,check=True)
    state('report_and_browser_ready_for_manual_review',totals=read(H/'stability_metrics.json')['totals'],decision=read(H/'native_series_complete.json')['decision'])
except Exception as error:state('failed',error=repr(error));raise
