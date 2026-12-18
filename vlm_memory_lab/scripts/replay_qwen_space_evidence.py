"""Replay saved sensors to explain an evidence denial; no model calls or physics."""
import argparse
import json
import os
from pathlib import Path
import shutil
import numpy as np

from decision_probe_controller import DecisionProbeController


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    source=a.native_dir.resolve();out=a.output_dir.resolve();out.mkdir(exist_ok=False)
    rt=json.loads((source/'runtime.json').read_text());samples=json.loads((source/'motion_samples.json').read_text())
    captures={x['step']:x for x in rt['captures']}
    roi=rt['current_view_grounding']['parsed']['front_edge_roi_xyxy']
    target=out/'target_region_replay_only.json';target.write_text(json.dumps({'all_checks_passed':True,'parsed':{'front_edge_roi_xyxy':roi},'scope':'recorded model region for post-run sensor replay; not new inference'})+'\n')
    for path in source.glob('rgbd_*.npz'):(out/path.name).symlink_to(os.path.relpath(path,out))
    observer=DecisionProbeController(rt,out,None,target)
    source_frames={t['commit']['source_frame_id']:t for t in rt['decision_probe']['turns']}
    rows=[]
    for row in samples:
        if row['step']<120:continue
        observer.sensor(row,captures.get(row['step']))
        if row['step'] not in captures or observer.frame['frame_id'] not in source_frames:continue
        turn=source_frames[observer.frame['frame_id']];now=row['time_s'];assessments={}
        for direction,v,w in [('forward',.03,0),('reverse',-.03,0),('left',0,.1),('right',0,-.1)]:
            result=observer.guard.assess(observer.pose,v,w,.2,
                lambda vertices,horizon:observer.cover.prove(vertices,now,horizon_s=horizon,anchor_id=observer.anchor,static_scene=True,query_origin_xy=observer.pose[:2],query_position_budget_m=.01,query_yaw_budget_rad=.01),
                support_valid=True,tracking_valid=observer.monitor.snapshot(now)['consistent'],occupied_points=np.concatenate([x for _,x in observer.occupied_history]))
            assessments[direction]=result
        expected={x['direction']:x['nominal_geometry_supported'] for x in turn['context']['current_short_segment_geometry_checks']}
        actual={k:x['geometry_supported'] for k,x in assessments.items()}
        rows.append({'observation_id':turn['context']['observation_id'],'frame_id':observer.frame['frame_id'],'time_s':now,
            'replay_matches_runtime_direction_support':expected==actual,'pose':observer.pose.tolist(),'pose_consistency':observer.monitor.snapshot(now),
            'assessments':assessments,'prior_revoked':observer.cover.cover.prior_revoked,'prior_revocation':observer.cover.cover.revocation,
            'remembered_depth_frames':len(observer.memory.frames)})
    checks={'all_three_decision_frames_replayed':len(rows)==3,'recorded_direction_results_reproduced':all(x['replay_matches_runtime_direction_support'] for x in rows),
        'last_forward_failure_is_missing_volume_evidence':rows[-1]['assessments']['forward']['reason']=='volume_not_proven_by_valid_depth',
        'last_pose_still_consistent':rows[-1]['pose_consistency']['consistent'],
        'reverse_still_geometrically_supported':rows[-1]['assessments']['reverse']['geometry_supported']}
    result={'scope':'post-run deterministic sensor/evidence replay, not a new motion or alternative successful outcome','checks':checks,'all_checks_passed':all(checks.values()),'rows':rows,'model_calls':0,'physics_steps':0,'actions':0}
    (out/'space_evidence.json').write_text(json.dumps(result,indent=2)+'\n');shutil.copy2(__file__,out/Path(__file__).name)
    print(json.dumps({'checks':checks,'last_forward':rows[-1]['assessments']['forward']},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=='__main__':raise SystemExit(main())
