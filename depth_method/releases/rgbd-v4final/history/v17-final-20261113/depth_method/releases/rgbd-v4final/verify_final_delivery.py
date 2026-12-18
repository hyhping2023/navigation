"""Verify final selection, retained evidence and completed authorized cleanup."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time

FINAL=Path(__file__).resolve().parent
ROOT=FINAL.parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def main():
    began=time.monotonic()
    while not (FINAL/'cleanup_receipt.json').exists():
        if time.monotonic()-began>43200:raise TimeoutError('Cleanup did not finish')
        time.sleep(5)
    cleanup=read(FINAL/'cleanup_receipt.json');assert cleanup['passed'],cleanup
    python=ROOT/'our_method/.venv/bin/python'
    env=dict(os.environ,TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (FINAL/'final_entry_verify.json').open('w') as stream:
        subprocess.run([str(python),str(ROOT/'depth_method/scripts/run_v4.py'),'--mode','verify'],
            cwd=ROOT,env=env,stdout=stream,check=True)
    verified=read(FINAL/'final_entry_verify.json')
    assert verified['selected_version']=='rgbd-v4final' and verified['frozen_source_files']==485
    assert verified['engineering_passed']==verified['engineering_total']==2284
    baseline=read(FINAL/'history/classroom_scene__current_evaluation.json')
    current=read(ROOT/'classroom_scene/current_evaluation.json')
    map_checks={n:sha(ROOT/n)==h for n,h in baseline['map_and_suite_sha256'].items()}
    assert all(map_checks.values()),map_checks
    assert current['navigation_runs']==baseline['navigation_runs'] and current['semantic_model_calls']==baseline['semantic_model_calls']
    assert current['latest_evaluation']==baseline['latest_evaluation']
    protected=read(ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v17/protected_artifact_baseline.json')
    assert sha(ROOT/'depth_method/final_selection.json')==protected['official_depth']
    assert sha(ROOT/'our_method/final_selection.json')==protected['official_radar']
    retained=[]
    for suffix in ['', '_repeat_01','_repeat_02']:
        folder=ROOT/'classroom_scene/evaluations'/('kitchen20_v4_operable_20261113_v16'+suffix)
        receipt=read(folder/'delivery_receipt.json')
        checks={n:sha(folder/n)==h for n,h in receipt['artifacts_sha256'].items()}
        assert all(checks.values()),checks
        assert (folder/'runs/kitchen20_12/native/kitchen20_12/decisions.jsonl').is_file()
        retained.append(dict(path=str(folder.relative_to(ROOT)),delivery_artifacts_unchanged=True,raw_navigation_retained=True))
    combined=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v16_stability'
    receipt=read(combined/'delivery_receipt.json')
    assert sha(combined/'index.html')==receipt['report_sha256']
    assert sha(combined/'browser_validation.json')==receipt['browser_sha256']
    plan=read(FINAL/'cleanup_plan.json')
    leftovers=[]
    for item in plan['eligible']:
        folder=ROOT/'classroom_scene/evaluations'/item['name']
        leftovers.extend(str(p.relative_to(ROOT)) for p in folder.iterdir() if p.is_dir() and not p.is_symlink())
        assert (FINAL/'history/experiments'/item['name']/'retained_metadata.json').is_file()
    assert not leftovers,leftovers
    assert all((ROOT/'classroom_scene/evaluations'/n).is_dir() for n in plan['preserved_full'])
    entry_bindings=read(FINAL/'entry_bindings.json')
    assert all(sha(ROOT/n)==h for n,h in entry_bindings.items())
    smoke=read(FINAL/'evidence/prepare_smoke/experiment.json')
    assert smoke['prepared_only'] and not smoke['native_actuation_started']
    assert not (FINAL/'evidence/prepare_smoke/native').exists()
    subprocess.run([str(python),str(FINAL/'build_summary.py')],cwd=ROOT,env=env,check=True)
    subprocess.run(['node',str(FINAL/'check_summary.cjs'),str(FINAL)],cwd=ROOT,env=env,check=True)
    state=dict(passed=True,selected_version='rgbd-v4final',policy_revision='rgbd-v4-target-centered-dev-v17',
        frozen_sources=485,engineering_passed=2284,engineering_total=2284,
        current_version_navigation_results=0,reference_version='v16',reference_trials=3,
        retained_reference_evidence=retained,retained_combined_report_sha256=sha(combined/'index.html'),
        map_and_suite_files_unchanged=len(map_checks),evaluation_counters_unchanged=True,
        cleanup_completed=True,cleaned_experiments=cleanup['cleaned_experiments'],
        deleted_files=cleanup['deleted_files'],deleted_logical_bytes=cleanup['deleted_logical_bytes'],
        counters_are_lower_bounds=cleanup.get('counters_are_lower_bounds',False),
        source_code_and_shared_assets_retained=True,navigation_runs_added=0,model_calls_added=0,
        final_report_sha256=sha(FINAL/'index.html'),browser_passed=read(FINAL/'browser_validation.json')['passed'],
        real_time_accepted=False,hardware_accepted=False)
    write(FINAL/'finalization_receipt.json',state)
    source=ROOT/'classroom_scene/evaluations/kitchen20_v4_operable_20261113_v17/work_state.json'
    old=read(source);old.update(phase='user_frozen_final_and_cleanup_complete',complete=True,
        final_release='depth_method/v4_final_selection.json',navigation_validation_completed=False,
        pending_navigation_cancelled_by_user_finalization=True,remaining=[])
    write(source,old)
    print(json.dumps({k:v for k,v in state.items() if k!='retained_reference_evidence'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
