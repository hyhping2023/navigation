"""Audit each completed case while other native instances are still running.

Uses the same frozen causal lease replay and receipt schema as the sequential
development audit. No policy runs are retried, and no old scores are changed.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from run_nav3d_development import ROOT,PYTHON,protected_assets


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    args = parser.parse_args()
    output = args.round.resolve()
    if (output/'completion_receipt.json').exists():
        raise FileExistsError('Completed audits are immutable')
    experiment = read(output/'experiment.json')
    frozen = read(output/'frozen_source_sha256.json')
    if any(sha(output/'frozen_source'/name)!=value for name,value in frozen.items()):
        raise RuntimeError('Frozen source mismatch')
    snapshot = output/'analysis_source_snapshot'
    snapshot.mkdir(exist_ok=False)
    sources = [Path(__file__),Path(__file__).with_name('validate_nav3d_experiment.py'),
               Path(__file__).with_name('build_nav3d_report.py'),
               Path(__file__).with_name('render_nav3d_case.py'),
               Path(__file__).with_name('nav3d_viewmaps.py')]
    for source in sources:
        shutil.copy2(source,snapshot/source.name)
    write(snapshot/'sha256.json',{s.name:sha(s) for s in sources})
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')

    def worker(name):
        folder = output/'native'/name
        began = time.monotonic()
        while not (folder/'result.json').exists():
            if (folder/'failure.json').exists():
                return dict(case=name,infrastructure_failure=read(folder/'failure.json'))
            if time.monotonic()-began>7200:
                return dict(case=name,infrastructure_failure='audit_wait_timeout_no_policy_retry')
            time.sleep(5)
        replay = output/(name+'_lease_replay.json')
        if replay.exists():
            raise FileExistsError('Existing causal replay must not be silently overwritten')
        with (output/(name+'_lease_replay.log')).open('w') as log:
            process = subprocess.run([str(PYTHON),str(output/'frozen_source/depth_method/scripts/replay_nav3d_leases.py'),
                '--case',str(folder),'--output',str(replay)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        result,score = read(folder/'result.json'),read(folder/'scoring_eval_only.json')
        decisions = [json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        errors = [path for path,value in read(folder/'source_sha256.json').items()
                  if sha(folder/'source_snapshot'/path)!=value or frozen.get(path)!=value]
        record = dict(case=name,outcome=result['outcome'],strict=score['strict_success'],
            practical=score['practical_success'],collisions=len(result['contacts']),frames=result['frames'],
            semantic_calls=result['semantic_calls'],
            stage2_nonzero_commands=sum(d['stage']==2 and any(d['command_vw']) for d in decisions),
            observation_views=max(d['stage2_observation_count'] for d in decisions),
            accepted_loops=decisions[-1]['slam']['accepted_loops'],
            map_rebuilds=decisions[-1]['map'].get('map_rebuilds',0),
            lease_replay=read(replay) if replay.exists() else dict(passed=False,returncode=process.returncode),
            frozen_source_errors=errors)
        write(output/(name+'_audited.json'),record)
        print(json.dumps(dict(case=name,audited=True,strict=record['strict'],
                              replay_passed=record['lease_replay']['passed'])),flush=True)
        return record

    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(experiment['cases'])) as pool:
        futures = [pool.submit(worker,name) for name in experiment['cases']]
        for future in concurrent.futures.as_completed(futures):
            records.append(future.result())
            write(output/'audit_progress.json',dict(completed=len(records),expected=len(futures),cases=records))
    by_name = {record['case']:record for record in records}
    records = [by_name[name] for name in experiment['cases']]
    summary = dict(revision=experiment['revision'],implementation_revision=experiment.get('implementation_revision'),
        scope='targeted_old_failure_development_regression',cases=records,
        executed=sum('outcome' in c for c in records),strict=sum(c.get('strict',False) for c in records),
        practical=sum(c.get('practical',False) for c in records),collisions=sum(c.get('collisions',0) for c in records),
        engineering_tests=experiment['engineering_tests'],protected_assets=protected_assets(),
        old_scores_rewritten=False,navigation_accepted=False,
        all_safety_replays_passed=all(c.get('lease_replay',{}).get('passed',False) for c in records),
        audit_entry='scripts/audit_nav3d_parallel_completion.py')
    write(output/'completion_receipt.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'}),flush=True)


if __name__ == '__main__':
    main()
