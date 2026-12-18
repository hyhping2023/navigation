"""Read completed optimization logs; never call a policy or change scores."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def semantic_provenance(folder,rows,result):
    """Match every new model call to the RGB recorded at that observation."""
    by_sequence={r['observation_sequence']:r for r in rows};errors=[];calls=0
    expected={'rgb_name','sequence','time_s','category'}
    config=json.loads((folder/'derived_config.json').read_text())
    experiment=config['development']['stage2_navigation'].get('semantic_experiment',{})
    for request in sorted((folder/'inference').glob('*.request.json')):
        req=json.loads(request.read_text());sequence=req['sequence'];row=by_sequence[sequence]
        stem=request.name.removesuffix('.request.json')
        receipt=json.loads((folder/'inference'/f'{stem}.receipt.json').read_text())
        capture=folder/'rgb'/f'{sequence:06d}.png';sent=folder/'inference'/req['rgb_name']
        same=hashlib.sha256(capture.read_bytes()).digest()==hashlib.sha256(sent.read_bytes()).digest()
        if (set(req)!=expected or not same or req['time_s']!=row['observation_time_s'] or
                receipt['sequence']!=sequence or receipt['time_s']!=req['time_s'] or
                req['category']!=row['goal_category']):
            errors.append(dict(sequence=sequence,error='request_or_receipt_source_mismatch'))
        if experiment.get('enabled'):
            actual=receipt.get('semantic_experiment',{})
            if actual.get('target_prompts')!=experiment['target_prompts'] or actual.get('threshold')!=config['perception']['threshold']:
                errors.append(dict(sequence=sequence,error='per_case_prompt_configuration_mismatch'))
        with np.load(folder/'inference'/f'{stem}.response.npz') as response:
            if response['masks'].shape[1:]!=(720,1280) or response['surface_masks'].shape[1:]!=(720,1280):
                errors.append(dict(sequence=sequence,error='mask_shape_mismatch'))
        calls+=1
    if calls!=result['semantic_calls']:errors.append(dict(error='model_call_count_mismatch'))
    for row in rows:
        task=row.get('task_navigation') or {}
        source=task.get('semantic_source_sequence')
        if source is not None and source>row['observation_sequence']:
            errors.append(dict(sequence=row['observation_sequence'],error='future_semantic_source'))
        if row['command_vw'][0]<0:errors.append(dict(sequence=row['observation_sequence'],error='reverse_command'))
    report=dict(passed=not errors,frames=len(rows),actual_model_calls=calls,
        current_native_RGB_matched_every_request=not errors,request_fields=sorted(expected),errors=errors)
    if errors:raise ValueError((str(folder),report))
    return report


def analyze(root):
    cases=[]
    for run in sorted(root.glob('run_v*')):
        experiment=json.loads((run/'experiment.json').read_text())
        for name in experiment['cases']:
            folder=run/'native'/name
            result=json.loads((folder/'result.json').read_text())
            rows=[json.loads(line) for line in (folder/'decisions.jsonl').open()]
            semantic=semantic_provenance(folder,rows,result)
            transit=[r for r in rows if r['stage']==2]
            stage3=next((r['observation_time_s'] for r in rows if r['stage']==3),None)
            reset_times=[];prepared=False;headings=0;previous_phase=None;commit_starts=[]
            for r in transit:
                corridor=r.get('stage2_approach_corridor')
                if corridor is not None:
                    # A missing diagnostic is not an unprepared transition.
                    current=bool(corridor.get('prepared',False))
                    if prepared and not current:reset_times.append(r['observation_time_s'])
                    prepared=current
                    phase=corridor.get('phase')
                    if phase=='heading' and phase!=previous_phase:headings+=1
                    previous_phase=phase
                entry=r.get('depth_v2',{}).get('entry_goal_commit',{})
                if entry.get('active') and entry.get('status') not in ('same_measured_entry',None):
                    commit_starts.append(dict(time_s=r['observation_time_s'],reason=entry['status']))
            states=np.load(folder/'states_eval_only.npy')
            started=transit[0]['observation_time_s'] if transit else result['sim_seconds']
            ended=stage3 if stage3 is not None else result['sim_seconds']
            step=np.diff(np.r_[states[:,0],result['sim_seconds']])
            eligible=(states[:,0]>=started)&(states[:,0]<ended)
            forward=eligible&(abs(states[:,5])>1e-9)
            turn=eligible&(abs(states[:,5])<=1e-9)&(abs(states[:,6])>1e-9)
            zero=eligible&(abs(states[:,5])<=1e-9)&(abs(states[:,6])<=1e-9)
            selected=states[eligible]
            record=dict(run=run.name,variant=experiment['variant'],case=name,
                budget_s=experiment['native_seconds_limit'],outcome=result['outcome'],
                stage2_s=started if transit else None,stage3_s=stage3,sim_seconds=result['sim_seconds'],
                wall_seconds=result['wall_seconds'],
                semantic_provenance=semantic,
                entry_prepared_to_unprepared_times_s=reset_times,entry_heading_phase_entries=headings,
                entry_commit_starts=commit_starts,
                receiver_applied_command_seconds=dict(forward=float(step[forward].sum()),
                    turn_only=float(step[turn].sum()),zero=float(step[zero].sum())),
                physical_observed_stage2_path_m=float(np.linalg.norm(np.diff(selected[:,1:3],axis=0),axis=1).sum()) if len(selected)>1 else 0.,
                physical_observed_stage2_total_yaw_rad=float(abs(np.arctan2(np.sin(np.diff(selected[:,4])),np.cos(np.diff(selected[:,4])))).sum()) if len(selected)>1 else 0.,
                planning_and_control_wall_p95_s=float(np.percentile([r['computation_timings_s']['planning_and_control_s'] for r in rows],95)),
                total_decision_wall_p95_s=float(np.percentile([r['computation_timings_s']['total_s'] for r in rows],95)))
            cases.append(record)
    data=dict(scope='completed_known_case_control_comparison_evaluation_only',cases=cases,
        new_native_executions=0,GT_or_future_information_input_to_policy=False,
        applied_command_duration_is_not_physical_velocity_classification=True,
        cross_revision_repeats_are_not_a_single_success_rate=True,
        wall_latency_not_hardware_realtime_acceptance=True)
    (root/'control_comparison_eval_only.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    analyze(parser.parse_args().root)
