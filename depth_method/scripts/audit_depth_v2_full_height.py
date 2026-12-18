"""Independent frozen causal replay, two completed cases in parallel."""
import argparse,concurrent.futures,json,os,subprocess
from pathlib import Path
from run_nav3d_development import ROOT,PYTHON,read,write,sha,protected_assets

def verify_startup_failure(output,failed):
    """A loading deadline can race with the first zero-command observation.

    Preserve that observation; never relabel a moving/started navigation run
    as an unscored startup failure. Legacy empty-decision receipts still work.
    """
    folder=output/'native'/failed['case']
    rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
    evidence=output/failed.get('failure_evidence_path',str((folder/'failure.json').relative_to(output)))
    zero_start=(not rows or len(rows)==1 and rows[0]['observation_sequence']==0 and
        rows[0]['observation_time_s']==0 and rows[0]['stage']==1 and
        not any(rows[0]['command_vw']) and not any(rows[0]['receiver_applied_vw']))
    valid=(not (folder/'result.json').exists() and failed['decision_frames']==len(rows) and zero_start and
        failed['strict'] is None and failed['practical'] is None and not failed['complete_navigation'] and
        sha(evidence)==failed['failure_sha256'] and sha(folder/'decisions.jsonl')==failed['decisions_sha256'] and
        sha(folder/'source_sha256.json')==failed['source_manifest_sha256'] and not failed['source_errors'] and
        all(sha(output/e['path'])==e['sha256'] for e in failed['evidence']))
    if not valid:raise ValueError('Invalid unscored startup failure evidence: '+failed['case'])
    return rows

def replay_inputs(output,folder):
    paths=[folder/'derived_config.json',folder/'decisions.jsonl',folder/'source_sha256.json',
           output/'frozen_source/depth_method/scripts/replay_nav3d_leases.py']
    paths+=sorted((folder/'rgb').glob('*.png'))+sorted((folder/'depth_f32').glob('*.npy'))
    paths+=[folder/'source_snapshot'/p for p in read(folder/'source_sha256.json')]
    return {str(p.relative_to(output)):sha(p) for p in paths}


def replay_completed_case(output,name):
    """Reuse only an identical completed causal replay with hashed inputs/output."""
    folder=output/'native'/name
    if not (folder/'result.json').exists():raise ValueError('Completed native case required')
    replay=output/(name+'_lease_replay.json');receipt=output/(name+'_lease_replay_inputs.json')
    inputs=replay_inputs(output,folder)
    if receipt.exists() and replay.exists():
        old=read(receipt)
        if old['inputs']==inputs and old['replay_sha256']==sha(replay):return read(replay)
        raise ValueError('Completed replay evidence changed; preserve and investigate: '+name)
    process=subprocess.run([str(PYTHON),str(output/'frozen_source/depth_method/scripts/replay_nav3d_leases.py'),
        '--case',str(folder),'--output',str(replay)],cwd=ROOT,
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),capture_output=True,text=True)
    (output/(name+'_lease_replay.log')).write_text(process.stdout+process.stderr)
    if not replay.exists():raise RuntimeError('Causal replay did not produce a result: '+name)
    if replay_inputs(output,folder)!=inputs:raise ValueError('Inputs changed during causal replay: '+name)
    write(receipt,dict(inputs=inputs,replay_sha256=sha(replay),returncode=process.returncode,
        audit_script_sha256=sha(Path(__file__)),source_case=str(folder)))
    result=read(replay)
    if process.returncode and result.get('passed'):raise RuntimeError('Replay exit/result mismatch')
    return result


def audit(output,allow_recorded_startup_failure=False):
    experiment=read(output/'experiment.json');frozen=read(output/'frozen_source_sha256.json')
    if experiment['revision'] not in ('rgbd-v2-full-height-single-map-dev-v1','rgbd-v2-full-height-ray-map-dev-v2',
                                     'rgbd-v2-staged-approach-dev-v1','rgbd-v2-staged-approach-dev-v2','rgbd-v2-staged-recovery-dev-v1','rgbd-v2-staged-recovery-dev-v2','rgbd-v2-staged-recovery-dev-v3','rgbd-v2-staged-recovery-dev-v4','rgbd-v2-staged-recovery-dev-v5','rgbd-v2-staged-recovery-dev-v6','rgbd-v2-staged-recovery-dev-v7','rgbd-v2-staged-recovery-dev-v8','rgbd-v2-staged-recovery-dev-v9','rgbd-v2-staged-recovery-dev-v10','rgbd-v2-staged-recovery-dev-v11','rgbd-v2-staged-recovery-dev-v12','rgbd-v2-staged-recovery-dev-v13','rgbd-v2-staged-recovery-dev-v14','rgbd-v2-staged-recovery-dev-v15','rgbd-v2-staged-recovery-dev-v16','rgbd-v2-staged-recovery-dev-v17','rgbd-v2-staged-recovery-dev-v18'):
        raise ValueError('Full-height candidate required')
    if any(sha(output/'frozen_source'/p)!=h for p,h in frozen.items()):raise ValueError('Frozen source changed')
    def one(name):
        folder=output/'native'/name
        if not (folder/'result.json').exists():raise ValueError('Complete native result required: '+name)
        result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
        replay_result=replay_completed_case(output,name)
        decisions=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
        source_errors=[p for p,h in read(folder/'source_sha256.json').items() if sha(folder/'source_snapshot'/p)!=h or frozen.get(p)!=h]
        cert=read(folder/'verified_start_setup_eval_only.json')
        assert cert['verified'] and cert['support_verified'] and not cert['hits'] and not cert['certificate_rolls']
        item=dict(case=name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
            collisions=int(bool(result['contacts']) or result['outcome']=='collision'),frames=result['frames'],semantic_calls=result['semantic_calls'],
            stage2_nonzero_commands=sum(d['stage']==2 and any(d['command_vw']) for d in decisions),
            observation_views=max(d['stage2_observation_count'] for d in decisions),accepted_loops=decisions[-1]['slam']['accepted_loops'],
            map_rebuilds=decisions[-1]['map'].get('map_rebuilds',0),
            lease_replay=replay_result,
            frozen_source_errors=source_errors,verified_start_receipt_sha256=sha(folder/'verified_start_setup_eval_only.json'))
        print(json.dumps(dict(case=name,replay_passed=item['lease_replay'].get('passed',False),frames=result['frames'])),flush=True)
        return item
    startup_failures=[]
    if allow_recorded_startup_failure:
        startup_failures=read(output/'startup_failure_receipt.json')['cases']
        for failed in startup_failures:
            folder=output/'native'/failed['case']
            if failed['case'] not in experiment['cases']:
                raise ValueError('Invalid unscored startup failure receipt')
            verify_startup_failure(output,failed)
    failed_names={x['case'] for x in startup_failures}
    names=[n for n in experiment['cases'] if n not in failed_names]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:cases=list(pool.map(one,names))
    summary=dict(revision=experiment['revision'],scope=experiment['scope'],cases=cases,
        executed=len(cases),strict=sum(c['strict'] for c in cases),practical=sum(c['practical'] for c in cases),
        planned=len(experiment['cases']),startup_failures=startup_failures,
        startup_failures_scored_as_navigation=False,safety_replay_scope='completed_navigation_cases_only',
        collisions=sum(c['collisions'] for c in cases),engineering_tests=experiment['engineering_tests'],
        engineering_passed=experiment.get('engineering_passed',experiment['engineering_tests']),
        engineering_failed=experiment.get('engineering_failed',0),
        all_engineering_checks_passed=experiment.get('all_engineering_checks_passed',True),
        validation_scope=experiment.get('validation_scope','all_checks'),real_time_accepted=False,
        frozen_runtime_files=len(frozen),protected_assets=protected_assets(),old_scores_rewritten=False,navigation_accepted=False,
        all_safety_replays_passed=all(c['lease_replay'].get('passed',False) and not c['frozen_source_errors'] for c in cases),
        audit_script_sha256=sha(Path(__file__)))
    write(output/'completion_receipt.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-recorded-startup-failure',action='store_true')
    a=p.parse_args();audit(a.output.resolve(),a.allow_recorded_startup_failure)
