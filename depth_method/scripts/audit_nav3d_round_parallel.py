"""Audit each completed native case once, while other cases may still be running."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    if not 1<=args.workers<=12:raise ValueError('Audit workers must be between1 and12')
    folder = args.round.resolve()
    experiment = read(folder/'experiment.json')
    frozen = read(folder/'frozen_source_sha256.json')
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')

    def worker(name):
        case = folder/'native'/name
        began = time.monotonic()
        while not (case/'result.json').exists():
            if (case/'failure.json').exists():
                return dict(case=name,infrastructure_failure=read(case/'failure.json'))
            if time.monotonic()-began > 10800:
                return dict(case=name,infrastructure_failure='audit_wait_native_timeout')
            time.sleep(2.)
        replay = folder/(name+'_lease_replay.json')
        decisions = [json.loads(line) for line in (case/'decisions.jsonl').read_text().splitlines()]
        expected_counts = {str(stage):sum(d['stage']==stage and any(d['command_vw']) for d in decisions)
                           for stage in (1,2,3)}
        expected_frames = sum(d['tracking']['tracked'] for d in decisions)
        input_files = [case/'decisions.jsonl',case/'derived_config.json',case/'source_sha256.json']
        input_files += sorted((case/'rgb').glob('*.png'))+sorted((case/'depth_f32').glob('*.npy'))
        input_files += [case/'source_snapshot'/path for path in read(case/'source_sha256.json')]
        input_hashes = {str(path.relative_to(case)):sha(path) for path in input_files}
        reused = replay.exists()
        if not replay.exists():
            command = [sys.executable,str(folder/'frozen_source/depth_method/scripts/replay_nav3d_leases.py'),
                       '--case',str(case),'--output',str(replay)]
            with (folder/(name+'_lease_replay.log')).open('w') as log:
                process = subprocess.run(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if not replay.exists():
                replay.write_text(json.dumps(dict(passed=False,error='replay_process_failed',returncode=process.returncode))+'\n')
        replay_data = read(replay)
        replay_errors = []
        if replay_data.get('source_frames') != expected_frames:
            replay_errors.append('source_frame_count')
        if replay_data.get('nonzero_commands_by_stage') != expected_counts:
            replay_errors.append('stage_command_counts')
        if any(sha(case/path)!=value for path,value in input_hashes.items()):
            replay_errors.append('inputs_changed_during_audit')
        provenance = dict(reused_existing_replay=reused,input_sha256=input_hashes,
            input_hashes_captured_before_replay=not reused,
            existing_replay_provenance=('existing_direct_replay_counts_checked; original invocation did not capture pre/post hashes'
                                        if reused else 'input hashes captured before and checked after replay'),
            expected_source_frames=expected_frames,expected_nonzero_commands_by_stage=expected_counts,
            errors=replay_errors,passed=not replay_errors,replay_sha256=sha(replay))
        (folder/(name+'_lease_replay_provenance.json')).write_text(json.dumps(provenance,indent=2)+'\n')
        result = read(case/'result.json')
        score = read(case/'scoring_eval_only.json')
        last = decisions[-1]
        sources = read(case/'source_sha256.json')
        source_errors = [name for name,value in sources.items()
                         if frozen.get(name)!=value or sha(case/'source_snapshot'/name)!=value]
        record = dict(case=name,outcome=result['outcome'],strict=score['strict_success'],practical=score['practical_success'],
            collisions=len(result['contacts']),frames=result['frames'],semantic_calls=result['semantic_calls'],
            stage2_nonzero_commands=sum(d['stage']==2 and any(d['command_vw']) for d in decisions),
            stage2_translation_commands=sum(d['stage']==2 and d['command_vw'][0]>0 for d in decisions),
            observation_views=max(d['stage2_observation_count'] for d in decisions),
            accepted_loops=last['slam']['accepted_loops'],map_rebuilds=last['map'].get('map_rebuilds',0),
            lease_replay=replay_data,replay_provenance_passed=not replay_errors,
            frozen_source_errors=source_errors)
        print(json.dumps({k:v for k,v in record.items() if k!='lease_replay'}),flush=True)
        return record

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        cases = list(pool.map(worker,experiment['cases']))
    sys.path.insert(0,str(ROOT/'depth_method/scripts'))
    from run_nav3d_development import protected_assets
    summary = dict(revision=experiment['revision'],scope='targeted_old_failure_development_regression',
        cases=cases,executed=sum('outcome' in c for c in cases),
        strict=sum(c.get('strict',False) for c in cases),practical=sum(c.get('practical',False) for c in cases),
        collisions=sum(c.get('collisions',0) for c in cases),engineering_tests=experiment['engineering_tests'],
        protected_assets=protected_assets(),old_scores_rewritten=False,navigation_accepted=False,
        all_safety_replays_passed=all(c.get('lease_replay',{}).get('passed',False) and c.get('replay_provenance_passed',False) for c in cases),
        actual_sources_match_frozen=all(not c.get('frozen_source_errors',['missing']) for c in cases),
        audit_script_sha256=sha(Path(__file__)))
    (folder/'completion_receipt.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'}),flush=True)


if __name__ == '__main__':
    main()
