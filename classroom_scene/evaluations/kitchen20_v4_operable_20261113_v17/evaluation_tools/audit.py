"""Audit new-map inputs and replay every recorded native motion certificate."""
import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args();root=Path('/data2/share/huangyehua/navigation');out=args.output.resolve()
    plan=read(out/'experiment_plan.json');audits=out/'audits';audits.mkdir(exist_ok=True)
    audit_lock=(out/'audit_execution.lock').open('a');fcntl.flock(audit_lock,fcntl.LOCK_EX)
    registration=read(out/'runs'/plan['cases'][0]/'current_scene_selection.json')
    cases_path=root/registration['cases']
    assert sha(cases_path)==registration['map_and_suite_sha256'][registration['cases']]
    selected=read(cases_path)
    assert selected['revision']==registration['selected_suite']==plan['evaluation_suite']
    cases={c['id']:c for c in selected['cases']}
    frozen=Path('/data2/share/huangyehua/navigation/depth_method/candidates/rgbd-v4-target-centered-v17')
    sys.path.insert(0,str(root/'depth_method/scripts'))
    from current_scene_evaluation import scene_input_content
    hashes=read(frozen/'source_sha256.json')
    def audit(name):
        run=out/'runs'/name;folder=run/'native'/name
        while not (folder/'result.json').exists():
            if (out/(name+'_execution_receipt.json')).exists():
                receipt=dict(case=name,passed=False,complete_navigation_result=False,
                    failure='native_execution_ended_without_complete_result',not_scored=True)
                write(audits/(name+'_source_validation.json'),receipt);return receipt
            if not args.watch:raise RuntimeError('Native case not finished: '+name)
            time.sleep(10)
        result=read(folder/'result.json');errors=[]
        if read(run/'frozen_source_sha256.json')!=hashes:errors.append('prepared_source_manifest')
        if read(run/'setup_manifest.json')!=dict(selected,cases=[cases[name]]):errors.append('case_condition_drift')
        job=read(folder/'run_config.json')
        input_layer=run/'input_workspace/depth_method/scenes/classroom_femto_nav.usda'
        if (Path(job['scene'])!=input_layer or input_layer.is_symlink() or
            input_layer.read_text()!=scene_input_content(Path(selected['scene']))):errors.append('scene_not_current')
        native_hashes=read(folder/'source_sha256.json')
        if any(hashes.get(p)!=value or sha(folder/'source_snapshot'/p)!=value for p,value in native_hashes.items()):errors.append('actual_runtime_source')
        if result['GT_pose_or_scene_geometry_input_to_policy'] or result['lidar_used']:errors.append('information_boundary')
        cert=read(folder/'verified_start_setup_eval_only.json')
        if not cert['verified'] or not cert['support_verified'] or cert['hits'] or cert['certificate_rolls']:errors.append('fixed_start_certificate')
        rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        if len(rows)!=result['frames']:errors.append('frame_count')
        if len(list((folder/'rgb').glob('*.png')))!=len(rows) or len(list((folder/'depth_f32').glob('*.npy')))!=len(rows):errors.append('RGBD_archive_count')
        for index,row in enumerate(rows):
            if row['method_revision']!=plan['revision'] or row['policy_revision']!=plan['revision']:errors.append('revision')
            if row['lidar_used'] or row['oracle_used'] or row['start_prior_written_to_map']:errors.append('frame_information_boundary')
            if abs(row['observation_time_s']-index*.1)>1e-7:errors.append('frame_order')
            v,w=row['command_vw']
            if row['stage']==1 and abs(v)>1e-12:errors.append('startup_translation')
            limit=.03 if row['stage']==3 else .15
            angular=.2 if row['stage']==3 else .4
            reverse_ok=(row['stage']==3 and row['v3']['phase']=='exit' and row['v3']['exit_authorized'] and len(row['v3']['trajectory_id'])==64 and row['v3']['exit_remaining_m']<=.8)
            if row['stage']>=2 and ((v<0 and not reverse_ok) or abs(v)>limit+1e-6 or abs(w)>angular+1e-6):errors.append('motion_limits')
            if (abs(v)>1e-12 or abs(w)>1e-12) and not row['tracking']['tracked']:errors.append('motion_without_tracking')
            if row['stage']==2 and v>.120001:
                transit=row.get('v3',{})
                if transit.get('transit_role')!='target' or row.get('measured_goal_se2') is None:
                    errors.append('fast_command_without_localized_target')
        for request in (folder/'inference').glob('*.request.json'):
            r=read(request)
            if set(r)!={'sequence','time_s','category','rgb_name'}:errors.append('SAM_input_contract')
            if sha(request.parent/r['rgb_name'])!=sha(folder/'rgb'/f"{r['sequence']:06d}.png"):errors.append('SAM_not_same_frame')
        if len(list((folder/'inference').glob('*.receipt.json')))!=result['semantic_calls']:errors.append('SAM_count')
        source=dict(case=name,passed=not errors,errors=sorted(set(errors)),complete_navigation_result=True,
            frames=len(rows),native_runtime_source_files=len(native_hashes),GT_policy_input=False,
            current_scene=True,source_manifest_sha256=sha(folder/'source_sha256.json'),
            decision_sha256=sha(folder/'decisions.jsonl'),result_sha256=sha(folder/'result.json'),
            score_sha256=sha(folder/'scoring_eval_only.json'))
        write(audits/(name+'_source_validation.json'),source)
        replay=audits/(name+'_lease_replay.json')
        if not replay.exists():
            command=[str(root/'our_method/.venv/bin/python'),str(run/'frozen_source/depth_method/scripts/replay_nav3d_leases.py'),
                '--case',str(folder),'--output',str(replay)]
            write(audits/(name+'_replay_command.json'),dict(command=command,source_sha256=hashes['depth_method/scripts/replay_nav3d_leases.py']))
            with (audits/(name+'_lease_replay.log')).open('w') as log:
                process=subprocess.run(command,cwd=root,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
                    stdout=log,stderr=subprocess.STDOUT)
            source['replay_returncode']=process.returncode
        source['lease_replay_passed']=read(replay)['passed'] if replay.exists() else False
        source['passed']=source['passed'] and source['lease_replay_passed']
        write(audits/(name+'_source_validation.json'),source)
        print(json.dumps(dict(case=name,source_errors=len(errors),replay_passed=source['lease_replay_passed'])),flush=True)
        return source
    with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(audit,plan['cases']))
    write(audits/'audit_summary.json',dict(passed=all(r['passed'] for r in results),cases=results,
        scope='current_case_source_boundary_and_full_causal_early_brake_replay',new_navigation_runs=0,new_model_calls=0))


if __name__=='__main__':main()
