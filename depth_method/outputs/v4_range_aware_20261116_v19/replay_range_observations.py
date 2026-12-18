"""Replay original RGB-D/SAM into measurement and observation arbitration only."""
from collections import Counter
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
CANDIDATE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v19'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v18_20261116_v1/runs/kitchen20_12'
sys.path[:0]=[str(CANDIDATE/'source/depth_method'),str(CANDIDATE/'source/our_method')]
from replay_sink_refresh import LoggedGraph,read,sha,plain
from femto_dev.navigation import NativeFrame
from rgbd_v4.range_aware_policy import RangeAwareViewPolicy
from rgbd_v4.view_refresh_policy import ViewRefreshPolicy
from rgbd_v4.view_refresh_track import ViewRegionTrack


def main():
    config=read(CASE/'derived_config.json')
    nav=config['development']['stage2_navigation']
    nav['revision']=nav['implementation_revision']=nav['v4']['revision']='rgbd-v4-target-centered-dev-v19'
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    graph=LoggedGraph()
    p=RangeAwareViewPolicy(config,'board')
    p.target=ViewRegionTrack(config,'board',p.adapter,graph)
    stationary=None;observations=[];inputs={};old_waits=0;new_interrupts=0
    try:
        for seq,row in enumerate(rows):
            stopped=bool(np.max(np.abs(row['receiver_applied_vw']))<=.005)
            stationary=(row['observation_time_s'] if stationary is None else stationary) if stopped else None
            receipt=CASE/'inference'/f'{seq:06d}.receipt.json'
            if not receipt.exists():continue
            data=read(receipt);assert data['category']=='board'
            graph.update(row['slam'])
            rgbp=CASE/'rgb'/f'{seq:06d}.png';depthp=CASE/'depth_f32'/f'{seq:06d}.npy'
            responsep=CASE/'inference'/f'{seq:06d}.response.npz'
            for path in (receipt,rgbp,depthp,responsep):inputs[str(path.relative_to(ROOT))]=sha(path)
            stamp=row['observation_time_s']
            frame=NativeFrame(np.asarray(Image.open(rgbp).convert('RGB')),np.load(depthp),stamp,stamp,stamp,seq)
            with np.load(responsep) as response:
                detections=[dict(mask=m.copy(),score=float(s)) for m,s in zip(response['masks'],response['scores'])]
            pose=np.asarray(row['estimated_pose_se2'])
            p.stage=row['stage'];p.current_applied=np.asarray(row['receiver_applied_vw'])
            p._stationary_since=stationary
            p.target.view_refresh_allowed_since_s=stationary if p.stage==2 else None
            source=SimpleNamespace(frame=frame,anchor=graph.anchor_id,odom_pose=pose,
                                   category='board',task_epoch=p.epoch)
            p.bearing_guide.observe(source,detections)
            accepted=p.target.update_native(frame,pose,detections)
            observation=copy.deepcopy(p.target.latest_observation)
            old_command=None;new_command=None
            # Compare at each original observation state; no future trajectory
            # is generated or represented as the result of these alternatives.
            if p.stage==2:
                p._view_action=None
                old_command=ViewRefreshPolicy._observe_current_view(p,frame,pose,stopped)
                old_status=p.status
                # Do not carry the old candidate's action/budget into v19.
                p._view_action=None;p.recovery.attempts=0;p._view_considered_sequence=-1
                p.transit_path=None;p.transit_role=None
                new_command=p._observe_current_view(frame,pose,stopped)
                new_interrupts+=new_command is not None
                old_waits+=old_command is not None
                assert new_command is None and p.target.fix is None
                assert p.recovery.attempts==0 and p._view_action is None
            else:old_status=None
            observations.append(dict(sequence=seq,time_s=stamp,stage=p.stage,
                targets=len(detections),accepted_geometry=bool(accepted),
                latest_view=None if observation is None else {k:v for k,v in observation.items() if k not in ('pose','anchor')},
                old_observation_override=old_command is not None,old_status=old_status,
                new_observation_override=new_command is not None,
                available_bearing_sources=len(p.bearing_guide.recent(stamp,'board',p.epoch,graph))))
        counts=Counter(r['stage'] for r in observations)
        complete=[r for r in observations if r['stage']==2 and r['targets'] and r['latest_view']['complete_view']]
        assert len(observations)==137 and len(complete)==85
        assert all(not r['latest_view']['metric_ready'] for r in complete)
        assert new_interrupts==0
        result=dict(passed=True,scope='Same archived observations and estimated poses; measurement/bearing/stop-arbitration components only.',
            limitations='No new motion or counterfactual navigation; map/path certificates checked separately. Old method comparisons start with no active view action.',
            navigation_runs=0,model_calls=0,ground_truth_used=False,observations=len(observations),
            stage_counts=dict(counts),complete_stage2_observations=len(complete),
            metric_ready_stage2_observations=sum(r['latest_view']['metric_ready'] for r in complete),
            old_observation_overrides=old_waits,new_observation_overrides=new_interrupts,
            accepted_geometry=sum(r['accepted_geometry'] for r in observations),
            inputs_sha256=inputs,decisions_sha256=sha(CASE/'decisions.jsonl'),details=observations)
        (OUT/'range_observation_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('details','inputs_sha256')}))
    finally:p.shutdown()


if __name__=='__main__':main()
