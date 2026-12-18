"""Compare archived-mm replay with same-time frozen maps; no navigation rerun."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
PRE=ROOT/'depth_method/outputs/femto_full36_20261029_preflight_v1'
CASE=ROOT/'depth_method/outputs/femto_full36_native_20261029_v1/station_transfer_continuous_session_12'
sys.path[:0]=[str(CASE/'source_snapshot/depth_method'),str(CASE/'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame,RotationReservationChecker
from femto_dev.three_stage import StaticVisibilityMap,BodySweep3D
from rgbnav.motion_lease import leased_motion_safe


def main():
    c=json.loads((CASE/'derived_config.json').read_text());g=StaticVisibilityMap(c)
    checker=BodySweep3D(g);adapter=NativeAdapter(c);rgb=np.zeros((720,1280,3),np.uint8)
    ds=[json.loads(s)for s in(CASE/'decisions.jsonl').read_text().splitlines()]
    states=np.load(CASE/'states_eval_only.npy');rotation=None;comparisons=[];failures=[]
    for i,d in enumerate(ds[:191]):
        t=d['observation_time_s'];pose=np.asarray(d['estimated_pose_se2']);command=np.asarray(d['command_vw'])
        checker.anchor=np.asarray(d['prior_anchor_se2'])if d['prior_anchor_se2']is not None else None
        if rotation is None:rotation=RotationReservationChecker(checker,pose,c['development']['startup'])
        if d['tracking']['tracked']:
            z=np.asarray(Image.open(CASE/'depth_mm'/f'{i:06d}.png'),np.float32)/1000;z[z==0]=np.nan
            frame=adapter.aligned_depth_grid(NativeFrame(rgb,z,t,t,t,i));g.integrate(frame,pose)
        if i in [0,180,185,190]:
            with np.load(CASE/'maps'/f'{i:06d}.npz')as m:
                native={tuple(a)for a in m['occupied_ijk']};replayed={tuple(a)for a in np.argwhere(g.occupied)}
                extra=np.asarray(sorted(replayed-native),int).reshape(-1,3)
                near=extra[np.linalg.norm(g.xy(extra[:,:2]),axis=1)<.6]if len(extra)else extra
                comparisons.append(dict(sequence=i,native_occupied=len(native),replay_occupied=len(replayed),
                    extra_occupied_voxels=len(replayed-native),missing_occupied_voxels=len(native-replayed),
                    extra_near_start_voxels=near.tolist(),
                    extra_near_start_xyz=np.column_stack((g.xy(near[:,:2]),g.z[near[:,2]])).tolist()if len(near)else[]))
        if np.any(command):
            prior=np.flatnonzero(states[:,0]<t-1e-7);applied=states[prior[-1],5:7]if len(prior)else np.zeros(2)
            chosen=rotation if d['stage']==1 else checker
            original=chosen.batch_poses;details=[]
            def inspect(poses,**kwargs):
                result=original(poses,**kwargs)
                if not result.all()and d['stage']==2:
                    bad=np.asarray(poses).reshape(-1,3)[np.flatnonzero(~result)[0]]
                    fresh=BodySweep3D(g);fresh.anchor=checker.anchor;fresh.batch_poses([bad])
                    details.append(dict(pose=bad.tolist(),reason=fresh.last_reason))
                return result
            chosen.batch_poses=inspect
            ok=leased_motion_safe(chosen,pose,applied,command)
            chosen.batch_poses=original
            if not ok:failures.append(dict(sequence=i,details=details))
    receipt=dict(scope='forensic_archived_mm_depth_comparison; no_GT_pose_or_future_map_input_to_motion_checks',
        original_native_scores_or_maps_modified=False,original_100_rejections_preserved=True,
        exact_float_sensor_depth_not_archived=True,comparisons=comparisons,first_rejections=failures)
    (PRE/'lease_replay_diagnostic.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
