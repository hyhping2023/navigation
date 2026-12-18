"""Causal motion-certificate audit using frozen code and archived measured depth.

This replays logged camera estimates (never evaluation GT). Archived millimetre
PNG depth has up to 0.5 mm quantisation relative to the live float renderer;
any rejection is retained rather than silently excluded from the audit.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    folder=a.case.resolve();snapshot=folder/'source_snapshot'
    sys.path[:0]=[str(snapshot/'depth_method'),str(snapshot/'our_method')]
    from femto_dev.navigation import NativeAdapter,NativeFrame,RotationReservationChecker
    from femto_dev.three_stage import StaticVisibilityMap,BodySweep3D
    from rgbnav.motion_lease import leased_motion_safe
    c=json.loads((folder/'derived_config.json').read_text());grid=StaticVisibilityMap(c);checker=BodySweep3D(grid);adapter=NativeAdapter(c)
    decisions=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()];states=np.load(folder/'states_eval_only.npy')
    rgb=np.zeros((720,1280,3),np.uint8);leg=None;counts={1:0,2:0,3:0};failures=[];started=time.monotonic();sources=0
    for i,d in enumerate(decisions):
        t=d['observation_time_s'];pose=np.asarray(d['estimated_pose_se2']);command=np.asarray(d['command_vw'])
        if d['leg']!=leg:
            leg=d['leg'];checker.anchor=np.asarray(d.get('prior_anchor_se2',pose)).copy();rotation=RotationReservationChecker(checker,pose,c['development']['startup'])
        if 'prior_anchor_se2'in d:
            checker.anchor=None if d['prior_anchor_se2']is None else np.asarray(d['prior_anchor_se2']).copy()
        if d['tracking']['tracked']:
            z=np.asarray(Image.open(folder/'depth_mm'/f'{i:06d}.png'),dtype=np.float32)/1000;z[z==0]=np.nan
            frame=adapter.aligned_depth_grid(NativeFrame(rgb,z,t,t,t,i));grid.integrate(frame,pose);sources+=1
        if np.any(command):
            prior=np.flatnonzero(states[:,0]<t-1e-7);applied=states[prior[-1],5:7] if len(prior) else np.zeros(2)
            ok=leased_motion_safe(rotation if d['stage']==1 else checker,pose,applied,command)
            counts[d['stage']]+=1
            if not ok:failures.append(dict(sequence=i,time_s=t,stage=d['stage'],command=command.tolist(),reason=(rotation if d['stage']==1 else checker).last_reason))
    report=dict(scope='causal_frozen_lease_and_all_early_braking_replay',case=str(folder),source_frames=sources,nonzero_commands_by_stage=counts,
        rejected_commands=failures,passed=not failures,depth_quantisation_m=.0005,pose_source='logged_RGBD_estimates_only',
        future_depth_or_GT_used=False,prior_filled_into_map=False,elapsed_wall_s=time.monotonic()-started)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
