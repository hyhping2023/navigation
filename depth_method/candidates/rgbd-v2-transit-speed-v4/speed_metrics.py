"""Compare actual post-run displacement and command duty with the prior run."""
import argparse
from collections import defaultdict
import json
import hashlib
import importlib.util
from pathlib import Path
import numpy as np


def read(path): return json.loads(path.read_text())


def metrics(folder):
    with (folder/'decisions.jsonl').open() as stream: rows=[json.loads(line) for line in stream]
    states=np.load(folder/'states_eval_only.npy')
    dt=np.diff(states[:,0]);distance=np.linalg.norm(np.diff(states[:,1:3],axis=0),axis=1)
    indices=np.maximum(0,np.searchsorted([r['observation_time_s'] for r in rows],states[:-1,0],side='right')-1)
    state_stages=np.array([rows[i]['stage'] for i in indices])
    stages={}
    for stage in (1,2,3):
        selected=[i for i,r in enumerate(rows[:-1]) if r['stage']==stage]
        if not selected: continue
        item=defaultdict(float);histogram=defaultdict(float);segments=0;moving=False
        for i in selected:
            row=rows[i];seconds=rows[i+1]['observation_time_s']-row['observation_time_s']
            v,w=row['command_vw'];forward=v>.001
            key='forward_command_s' if forward else 'pivot_command_s' if abs(w)>.001 else 'stop_command_s'
            item['duration_s']+=seconds;item[key]+=seconds;histogram[str(round(v,4))]+=seconds
            if forward and not moving: segments+=1
            moving=forward
        for key in ('forward_command_s','pivot_command_s','stop_command_s'): item.setdefault(key,0.)
        mask=state_stages==stage
        item['actual_path_m']=float(distance[mask].sum())
        item['actual_phase_mean_m_s']=float(distance[mask].sum()/dt[mask].sum())
        item['forward_segments']=segments
        item['command_speed_seconds']=dict(histogram)
        item['maximum_requested_speed_m_s']=max(rows[i]['command_vw'][0] for i in selected)
        stages[str(stage)]=dict(item)
    result=read(folder/'result.json');score=read(folder/'scoring_eval_only.json')
    return dict(policy=result['policy_revision'],outcome=result['outcome'],sim_seconds=result['sim_seconds'],
        wall_seconds=result.get('wall_seconds'),stages=stages,actual_path_m=float(distance.sum()),
        stage2_first_s=next((r['observation_time_s'] for r in rows if r['stage']==2),None),
        stage3_first_s=next((r['observation_time_s'] for r in rows if r['stage']==3),None),
        first_target_anchor_s=next((r['observation_time_s'] for r in rows if r.get('target_identity_anchor')),None),
        first_fast_command_s=next((r['observation_time_s'] for r in rows if r['stage']==2 and r['command_vw'][0]>.120001),None),
        tracking_loss_frames=sum(not r['tracking']['tracked'] for r in rows),
        collision=bool(result['contacts']) or result['outcome']=='collision',strict=score['strict_success'],practical=score['practical_success'],
        source_completed=score.get('source_completed'),second_leg_started=any(r.get('leg',0)>0 for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();plan=read(out/'experiment_plan.json')
    baseline=Path(plan['baseline_case_directory']);name=plan['cases'][0]
    old=metrics(baseline);new=metrics(out/'runs'/name/'native'/name)
    folder=out/'runs'/name/'native'/name
    result=read(folder/'result.json')
    if result['sim_seconds']==120. and not result['leg_results']:
        # The task score concerns the eventual sink. Diagnose the still-active
        # source station separately, after all policy execution has finished.
        category=result['last_decision']['goal_category']
        definitions=read(folder/'station_goal_definitions_eval_only.json')['definitions']
        path=folder/'source_snapshot/depth_method/evaluation/full36.py'
        spec=importlib.util.spec_from_file_location('speed_source_endpoint_evaluator',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        states=np.load(folder/'states_eval_only.npy');state=states[-1]
        config=read(folder/'derived_config.json')
        evaluation=module.score_surface([state[1],state[2],state[4]],definitions[category],
            config['robot']['collision_boxes_base'],result['outcome'],result['contacts'])
        diagnostic=dict(scope='post_run_source_station_endpoint_diagnostic_only',policy_input=False,
            original_score_rewritten=False,source_leg_completed=False,state_time_s=float(state[0]),
            state_is_last_saved_before_final_braking=True,
            original_scoring_function_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),evaluation=evaluation)
        (folder/'source_endpoint_diagnostic_eval_only.json').write_text(json.dumps(diagnostic,ensure_ascii=False,indent=2)+'\n')
    summary=dict(scope='same_initial_case_post_run_speed_comparison_not_independent_tasks',case=name,
        ground_truth_policy_input=False,original_score_rewritten=False,baseline=old,candidate=new,
        changed_observation_trajectory_can_change_detection_and_route=True,
        phase3_entry_earlier_s=(old['stage3_first_s']-new['stage3_first_s']
            if old['stage3_first_s'] is not None and new['stage3_first_s'] is not None else None),
        realtime_accepted=False)
    (out/'speed_comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('baseline','candidate')}),flush=True)


if __name__=='__main__': main()
