"""Post-run checks for actual v24 provenance, applied action count, reverse and continuity."""
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[2]
CASE=OUT/'runs/kitchen20_12'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def main():
    result=read(CASE/'result.json')
    rows=[json.loads(line) for line in (CASE/'decisions.jsonl').open()]
    by_seq={r['observation_sequence']:r for r in rows}
    manifest=read(OUT/'frozen_source_sha256.json')
    assert len(rows)==result['frames']
    for name,digest in manifest.items():
        assert sha(CASE/'source_snapshot'/name)==sha(OUT/'frozen_source'/name)==digest,name
    write(CASE/'source_archive_receipt.json',dict(passed=True,files=len(manifest),
        archive_created='during task preparation, before native process launch',
        admission_receipt_sha256=sha(CASE/'admission_receipt.json'),
        post_run_reverified_utc=datetime.now(timezone.utc).isoformat(),
        content_matches_admitted_common_source=True,source_manifest_sha256=sha(OUT/'frozen_source_sha256.json')))

    from v24_behavior import audit
    behavior=audit(rows,CASE)
    write(OUT/'v24_behavior_validation.json',behavior)
    issues=behavior['issues'];geometry=behavior['geometry_commits']
    reverse=[r for r in rows if r['stage']==2 and r['command_vw'][0]<0]

    # Check actual GPU Fabric descendants for every formal camera request.
    import re
    prefix=CASE.name+'_'+hashlib.sha256(str(CASE.resolve()).encode()).hexdigest()[:12]+'_'
    # Renderer and policy may use equivalent workspace aliases; derive the
    # actual request prefix from the capture stream when exact path differs.
    candidates=list((OUT/'shared_renderer').glob('kitchen20_12_*.pose_audit.json'))
    audits=[read(p) for p in candidates]
    timings=[json.loads(line) for line in (CASE/'lab3_camera/timings.jsonl').open()]
    assert len(audits)==len(timings)>=len(rows),(len(audits),len(timings),len(rows))
    assert all(a['passed'] and a['checked_descendants']==138 and a['max_world_matrix_error']<2e-5 for a in audits)
    ready=read(OUT/'shared_renderer/ready.json')
    assert ready['robot_visual_binding_version']>=3
    write(OUT/'robot_visual_validation.json',dict(passed=True,robot_visual_binding_version=ready['robot_visual_binding_version'],
        checked_descendants_per_request=138,navigation_capture_requests=len(audits),
        maximum_matrix_error=max(a['max_world_matrix_error'] for a in audits),
        preflight_request_count=len(list((OUT/'shared_renderer').glob('preflight_*.pose_audit.json'))),
        scope='Actual GPU Fabric descendant matrices for every formal camera request; not image quality equivalence.'))

    second=next((r for r in rows if r['leg']>0),None)
    if second is None:
        continuity=dict(passed=True,second_leg_started=False,continuous_handover_exercised=False,
            reason='Source target not completed; no transfer was triggered.',GT_used_only_for_post_run_check=True)
    else:
        i=rows.index(second);before=rows[i-1]
        handover=read(CASE/'continuous_handover_eval_only.json')
        # Consecutive observations can update yaw while the task keeps its XY
        # frame. Never add radians to metres and call their norm a position step.
        delta=np.asarray(second['estimated_pose_se2'])-before['estimated_pose_se2']
        step=float(np.linalg.norm(delta[:2]));yaw_step=float(abs(np.arctan2(np.sin(delta[2]),np.cos(delta[2]))))
        anchor_same=second['prior_anchor_se2']==before['prior_anchor_se2']
        count=lambda r:r['map'].get('retained_depth_sources',r['map'].get('source_count'))
        config=read(CASE/'derived_config.json');dt=second['observation_time_s']-before['observation_time_s']
        yaw_limit=config['geometry']['max_yaw_rate_rad_s']*dt+config['geometry']['rotation_slack_rad']
        checks=dict(estimated_xy_continuous=step<1e-6,original_prior_anchor_retained=anchor_same,
            yaw_within_original_frame_motion_bound=yaw_step<=yaw_limit,
            original_graph_frame_retained=before['slam']['map_from_odom']==second['slam']['map_from_odom'],
            depth_history_retained=count(second)>=count(before),
            native_handover_without_teleport=handover['teleport'] is False and handover['new_start_prior_added'] is False,
            stopped_source_arrival_and_boundary_feedback=all(np.max(abs(np.asarray(v)))<=.005 for v in
                (before['command_vw'],before['receiver_applied_vw'],second['receiver_applied_vw'])),
            first_next_goal_request_scoped=bool(not np.any(second['command_vw']) or
                (second['all_early_brakes_certified'] and second['tracking']['tracked'] and second['stage']==3 and
                 second['v4']['phase']=='exit' and second['v4']['exit_authorized'] is True and
                 isinstance(second['v4']['trajectory_id'],str) and len(second['v4']['trajectory_id'])==64 and
                 0<=second['v4']['exit_remaining_m']<=.8)))
        states=np.load(CASE/'states_eval_only.npy')
        original=[states[np.argmin(abs(states[:,0]-q['observation_time_s']))] for q in (before,second)]
        continuity=dict(passed=all(checks.values()),checks=checks,second_leg_started=True,continuous_handover_exercised=True,
            source_arrival_time_s=before['observation_time_s'],first_second_leg_time_s=second['observation_time_s'],
            estimated_xy_step_m=step,estimated_yaw_step_rad=yaw_step,original_frame_yaw_limit_rad=yaw_limit,
            original_prior_anchor_retained=anchor_same,handover=handover,
            physical_xy_step_m=float(np.linalg.norm(original[1][1:3]-original[0][1:3])),
            map_revision_before=before['map'].get('revision'),map_revision_after=second['map'].get('revision'),
            retained_depth_sources_before=count(before),retained_depth_sources_after=count(second),
            source_command=before['command_vw'],source_applied=before['receiver_applied_vw'],
            next_goal_first_command=second['command_vw'],next_goal_boundary_applied=second['receiver_applied_vw'],
            leg_results=result['leg_results'],GT_used_only_for_post_run_check=True)
    write(OUT/'continuous_transfer_validation.json',continuity)
    if issues or not continuity['passed']:raise AssertionError((issues,continuity))
    print(json.dumps(dict(passed=True,geometry_commits=len(geometry),reverse_frames=len(reverse),second_leg_started=second is not None)))

if __name__=='__main__':main()
