"""Post-run startup and whole-task outcomes; ground truth is evaluation only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();plan=json.loads((out/'experiment_plan.json').read_text())
    cases=[]
    for name in plan['cases']:
        folder=out/'runs'/name/'native'/name
        if not (folder/'result.json').exists():continue
        result=json.loads((folder/'result.json').read_text())
        score=json.loads((folder/'scoring_eval_only.json').read_text())
        rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        # Saved state is opened only in this post-run evaluator.
        states=np.load(folder/'states_eval_only.npy');origin=states[0]
        c,s=math.cos(origin[4]),math.sin(origin[4]);rotation=np.array([[c,s],[-s,c]])
        errors=[]
        for row in rows:
            truth=states[np.argmin(abs(states[:,0]-row['observation_time_s']))]
            estimate=np.asarray(row['estimated_pose_se2'])
            actual_xy=(truth[1:3]-origin[1:3])@rotation.T
            yaw=truth[4]-origin[4]-estimate[2]
            errors.append((float(np.linalg.norm(actual_xy-estimate[:2])),
                abs(math.degrees(math.atan2(math.sin(yaw),math.cos(yaw))))))
        errors=np.asarray(errors);startup=np.array([r['stage']==1 for r in rows])
        phase2=[r['observation_time_s'] for r in rows if r['stage']>=2]
        phase3=[r['observation_time_s'] for r in rows if r['stage']>=3]
        nonzero=[r for r in rows if any(abs(v)>1e-10 for v in r['command_vw'])]
        item=dict(case=name,outcome=result['outcome'],frames=len(rows),sim_seconds=result['sim_seconds'],
            startup_completed=bool(phase2),stage2_first_s=phase2[0] if phase2 else None,
            stage3_first_s=phase3[0] if phase3 else None,
            startup_tracking_loss_frames=sum(r['stage']==1 and not r['tracking']['tracked'] for r in rows),
            total_tracking_loss_frames=sum(not r['tracking']['tracked'] for r in rows),
            initialization_reason=rows[0]['tracking']['reason'],
            max_startup_yaw_error_deg_evaluation_only=float(errors[startup,1].max()) if startup.any() else None,
            max_position_error_m_evaluation_only=float(errors[:,0].max()),
            max_yaw_error_deg_evaluation_only=float(errors[:,1].max()),
            nonzero_commands=len(nonzero),motion_without_tracking=sum(not r['tracking']['tracked'] for r in nonzero),
            strict=score['strict_success'],practical=score['practical_success'],
            collision=bool(result['contacts']) or result['outcome']=='collision',
            unique_contacts=sorted({tuple(pair) for pair in result['contacts']}),
            semantic_calls=result['semantic_calls'])
        timing=np.array([r.get('computation_timings_s',{}).get('total_s',0.) for r in rows])
        localized=np.array([r.get('computation_timings_s',{}).get('localization_s',0.) for r in rows])
        planning=np.array([r.get('computation_timings_s',{}).get('planning_and_control_s',0.) for r in rows])
        item.update(tracking_reasons=dict(Counter(r['tracking']['reason'] for r in rows)),
            stage2_first_tracking_loss_s=next((r['observation_time_s'] for r in rows if r['stage']>=2 and not r['tracking']['tracked']),None),
            controlled_navigation_pivot_frames=sum(r.get('stationary_pose_constraint_during_navigation',False) for r in rows),
            adaptive_depth_frames=sum(r['tracking']['reason'] in ('measured_depth_stationary_yaw_icp','depth_yaw_origin_initialized') and r.get('slam',{}).get('stationary_yaw_registration',{}).get('sample_stride',6)<6 for r in rows),
            computation_p50_s=float(np.median(timing)),computation_p95_s=float(np.percentile(timing,95)),
            computation_max_s=float(timing.max()),slowest_observation_time_s=rows[int(np.argmax(timing))]['observation_time_s'],
            localization_p95_s=float(np.percentile(localized,95)),planning_max_s=float(planning.max()))
        semantics=[json.loads(path.read_text()) for path in sorted((folder/'inference').glob('*.receipt.json'))]
        item.update(first_target_detection_s=next((r['time_s'] for r in semantics if r.get('targets',0)>0),None),
            target_detection_calls=sum(r.get('targets',0)>0 for r in semantics),
            first_metric_goal_s=next((r['observation_time_s'] for r in rows if r.get('measured_goal_se2') is not None),None),
            first_target_anchor_s=next((r['observation_time_s'] for r in rows if r.get('target_identity_anchor')),None),
            first_fast_command_s=next((r['observation_time_s'] for r in rows if r['stage']==2 and r['command_vw'][0]>.120001),None),
            fast_command_frames=sum(r['stage']==2 and r['command_vw'][0]>.120001 for r in rows))
        cases.append(item)
    summary=dict(scope='post_run_startup_repair_and_original_whole_task_scores',policy_input=False,
        planned=len(plan['cases']),completed=len(cases),startup_completed=sum(c['startup_completed'] for c in cases),
        all_startups_completed=len(cases)==len(plan['cases']) and all(c['startup_completed'] for c in cases),
        strict=sum(c['strict'] for c in cases),practical=sum(c['practical'] for c in cases),
        collisions=sum(c['collision'] for c in cases),cases=cases)
    (out/'startup_validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='cases'}))


if __name__=='__main__':main()
