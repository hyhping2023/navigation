"""Prepare or run the final R16 SLAM navigation on ten fixed test cases."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import subprocess

from rgbnav.contracts import load_config
from rgbnav.evaluation import prepare,read_json,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();project=Path(__file__).resolve().parents[1]
    baseline=project/'outputs/test_v76_r16_three_stage_10_20261024'
    prior=read_json(baseline/'manifest.json');config=project/'config/method_r16_final.json'
    current=load_config(config);expected=copy.deepcopy(prior['adapter_config'])
    expected['lidar']['rtx_probe']=current['lidar']['rtx_probe']
    if current!=expected:raise ValueError('Final algorithm settings differ from the validated R16')
    ids=[c['id'] for c in prior['cases']]
    root=a.output.resolve();m=prepare(root,'test_same_layout',config,10,120.,ids,False)
    # Research modules may share rgbnav/ without entering the default R16
    # import graph. Keep every validated runtime hash exact while allowing
    # those additional files to be frozen in the new reproduction snapshot.
    validated=prior['evaluation_source_sha256']
    actual=m['evaluation_source_sha256']
    if any(actual.get(name)!=digest for name,digest in validated.items()):
        raise ValueError('A validated R16 runtime source differs from the original')
    additional=sorted(set(actual)-set(validated))
    m.update(validated_r16_source_sha256=validated,
             additional_research_sources_in_snapshot=additional,
             validated_r16_runtime_unchanged=True)
    for c,old in zip(m['cases'],prior['cases']):
        assert c['initial_state']==old['initial_state'] and c['reference_sha256']==old['reference_sha256']
    settings=current['practical_motion']
    m.update(baseline_evaluation=str(baseline.relative_to(project)),
        config_source_file='config/method_r16_final.json',retest_reused_cases=True,
        fresh_holdout_result=False,benchmark_contract_unchanged=True,
        practical_evaluation=dict(position_tolerance_m=settings['evaluation_only_position_tolerance_m'],
            heading_tolerance_rad=settings['evaluation_only_heading_tolerance_rad'],
            target_visible_required=True,collision_forbidden=True,settled_stop_required=True,
            reference_endpoint_is_evaluation_only=True,original_strict_score_retained=True,
            thresholds_declared_before_rollout=True))
    write_json(root/'manifest.json',m)
    for rel,digest in m['evaluation_source_sha256'].items():
        assert sha256(project/rel)==digest
        dest=root/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(project/rel,dest)
    for rel in ('scripts/audit_curved_paths.py','scripts/run_r16_test10.py','config/method_r16_final.json'):
        dest=root/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(project/rel,dest)
    checks=read_json(project/'docs/r16_finalization_validation.json')
    if not checks['regressions']['passed']:
        raise RuntimeError('R16 regression validation is missing or failed')
    write_json(root/'preflight.json',dict(passed=True,regressions_passed=checks['regressions']['count'],
        reused_unchanged_runtime_regressions=True,runtime_sources=len(m['evaluation_source_sha256']),
        requested_cases=10,same_initializations=True,same_reference_hashes=True,
        original_scoring_unchanged=True,rendering_unchanged=True,max_episode_seconds=120))
    if a.prepare_only:
        print(dict(prepared=10,evaluation=str(root)));return
    env=os.environ.copy();env.update(PYTHONPATH=str(project),PYTHONUNBUFFERED='1')
    cmd=[str(project/'.venv/bin/python'),'-m','rgbnav.rollout','--evaluation',str(root),'--test-subset']
    with (root/'supervisor.log').open('w') as stream:
        child=subprocess.Popen(cmd,cwd=project,env=env,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(root/'supervisor_process.json',dict(pid=child.pid,command=cmd))
    print(dict(pid=child.pid,evaluation=str(root)))


if __name__=='__main__':main()
