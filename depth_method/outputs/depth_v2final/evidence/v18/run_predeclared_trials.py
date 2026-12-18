"""Three predeclared fresh trials; no adaptive native retry or policy change."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,shutil,subprocess,time
H=Path(__file__).resolve().parent;R=H.parents[2];PY=R/'our_method/.venv/bin/python'
read=lambda p:json.loads(p.read_text())
write=lambda p,d:p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def state(phase,**kw):write(H/'series_status.json',dict(phase=phase,**kw))
try:
    state('waiting_for_original_complete_engineering_gate')
    deadline=time.monotonic()+2400
    while 'Original full preparation complete' not in (H/'prepare_process.log').read_text():
        gate=H/'run_01/engineering_gate.json'
        if gate.exists() and not read(gate)['functional_gate_passed']:raise RuntimeError('Full original gate blocked; no native')
        if 'Traceback' in (H/'prepare_process.log').read_text():raise RuntimeError('Preparation failed; no native')
        if time.monotonic()>deadline:raise TimeoutError('No completed preparation')
        time.sleep(5)
    first=H/'run_01';frozen=read(first/'frozen_source_sha256.json')
    assert all(sha(R/p)==v==sha(first/'frozen_source'/p) for p,v in frozen.items())
    assert not (first/'native').exists()
    original=read(first/'experiment.json');assert original['cases']==['door_cold_start_09']
    assert original['entry']=='depth_method/scripts/run_depth_v2_single_case_stability.py'
    for index in [2,3]:
        target=H/f'run_{index:02d}';shutil.copytree(first,target,symlinks=True)
        authorization=read(H/f'authorization_trial_{index:02d}.json')
        write(target/'validation_authorization.json',authorization)
        record=read(target/'experiment.json')
        record.update(output=str(target),trial_index=index,
            validation_authorization_sha256=sha(target/'validation_authorization.json'),
            engineering_evidence_reused_from=str(first),engineering_reuse_is_identical_source_not_a_new_test_run=True)
        write(target/'experiment.json',record)
        write(target/'preparation_reuse_receipt.json',dict(source=str(first),
            original_gate_sha256=sha(first/'engineering_gate.json'),original_xml_sha256=sha(first/'engineering_tests.xml'),
            frozen_source_sha256=frozen,same_policy_and_test_sources=True,created_before_first_trial=True))
    write(H/'trials_prepared_receipt.json',dict(trials=3,all_prepared_before_first_native=True,
        full_engineering_runs=1,engineering_evidence_reused_for_identical_sources=True,
        native_automatic_retries=0,created_utc=datetime.now(timezone.utc).isoformat()))
    outcomes=[]
    for index,gpu in [(1,0),(2,1),(3,0)]:
        run=H/f'run_{index:02d}'
        assert all(sha(R/p)==v for p,v in frozen.items()),'Source changed during stability measurement'
        state('native_trial_running',trial=index,completed=outcomes)
        with (H/f'trial_{index:02d}_native.log').open('w') as log:
            process=subprocess.run([str(PY),'depth_method/scripts/run_depth_v2_single_case_stability.py',
                '--revision','v18','--mode','native','--output',str(run),'--gpu',str(gpu),'--semantic-gpu','6'],cwd=R,
                env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
                stdout=log,stderr=subprocess.STDOUT)
        if process.returncode:raise RuntimeError(f'Trial{index} infrastructure failure; no automatic retry')
        folder=run/'native/door_cold_start_09';result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
        assert all(x['confirmed_quiescent'] for x in read(run/'native/owned_process_cleanup.json'))
        outcomes.append(dict(trial=index,run=run.name,outcome=result['outcome'],sim_s=result['sim_seconds'],
            strict=score['strict_success'],practical=score['practical_success'],contacts=len(result['contacts']),
            gpu=gpu,case=result['case']))
        write(H/'completed_trial_results.json',outcomes)
        print(json.dumps(outcomes[-1]),flush=True)
        if not score['strict_success'] or result['contacts'] or result['outcome']=='collision':
            raise RuntimeError('Fixed-source strict stability criterion failed; preserve actual trial, stop all unstarted trials for diagnosis, no native retry')
    stable=all(x['strict'] and not x['contacts'] for x in outcomes)
    write(H/'native_series_complete.json',dict(trials=outcomes,completed=3,
        stable_by_predeclared_single_case_criterion=stable,algorithm_changed=True,
        decision='retain_v18_stop_optimization_for_this_baseline' if stable else 'diagnose_observed_failure_before_separate_revision',
        distinct_test_cases=1,not_a_heldout_success_rate=True,real_time_accepted=False))
    state('native_series_complete',completed=outcomes,stable=stable)
except Exception as error:
    state('failed',error=repr(error));raise
