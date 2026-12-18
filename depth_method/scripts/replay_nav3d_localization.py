"""Causal RGB-D-only localization replay on recorded sensor frames, no GT."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--local-graph',action='store_true')
    p.add_argument('--joint-depth',action='store_true')
    p.add_argument('--joint-method',choices=['bidirectional_override','joint_residual'],default='bidirectional_override')
    p.add_argument('--depth-weight',type=float,default=.25)
    p.add_argument('--baseline',action='store_true',help='Disable optional front-end and local graph refinements')
    p.add_argument('--vertical-depth-only',action='store_true',help='Offline estimator experiment: omit normals uninformative for planar motion')
    a=p.parse_args();root=Path(__file__).resolve().parents[2];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    hashes={}
    for directory,pattern in [('femto_dev','*.py'),('rgbdnav','*.py'),('config','*.json'),('assets','femto_nominal_self_depth.*')]:
        for src in (root/'depth_method'/directory).glob(pattern):
            relative=src.relative_to(root/'depth_method');dest=out/'source_snapshot'/relative
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
            hashes[str(relative)]=hashlib.sha256(src.read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    sys.path[:0]=[str(out/'source_snapshot'),str(root/'our_method')]
    import numpy as np
    from PIL import Image
    from femto_dev.stage2_nav3d import load_nav3d
    from femto_dev.stage2_slam import KeyframeSLAM
    from femto_dev.navigation import NativeAdapter,NativeFrame
    c=load_nav3d(out/'source_snapshot/config'/a.config.name)
    if a.baseline and (a.local_graph or a.joint_depth or a.vertical_depth_only):raise ValueError('Baseline has no optional refinements')
    if a.vertical_depth_only and not a.joint_depth:raise ValueError('Normal-selection experiment requires joint depth')
    c['development']['stage2_navigation']['slam']['local_refinement']={'enabled':not(a.baseline or a.local_graph or a.joint_depth)}
    c['development']['stage2_navigation']['slam']['local_graph']={'enabled':a.local_graph}
    c['development']['stage2_navigation']['slam']['joint_depth']={'enabled':a.joint_depth,'method':a.joint_method,'depth_weight':a.depth_weight}
    if a.vertical_depth_only:
        from femto_dev import stage2_registration
        original=stage2_registration.fit_joint_rgbd
        def informative_fit(sf,tf,source,target,normals,seed,depth_weight=.25):
            good=np.linalg.norm(normals[:,:2],axis=1)>.2
            return original(sf,tf,source,target[good],normals[good],seed,depth_weight)
        stage2_registration.fit_joint_rgbd=informative_fit
    c['offline_registration_experiment']={'vertical_depth_only':a.vertical_depth_only,
        'used_for_navigation':False,'baseline':a.baseline}
    shutil.copy2(__file__,out/'analysis_replay_source.py')
    adapter=NativeAdapter(c);slam=KeyframeSLAM(c,adapter)
    (out/'replay_config.json').write_text(json.dumps(c,indent=2)+'\n')
    rows=[json.loads(s) for s in (a.case/'decisions.jsonl').read_text().splitlines()]
    began=time.monotonic();reasons=Counter();quality=Counter();tracked=0
    with (out/'localization_trace.jsonl').open('w') as f:
        for i,row in enumerate(rows):
            stamp=row['observation_time_s']
            color=np.asarray(Image.open(a.case/'rgb'/f'{i:06d}.png').convert('RGB'))
            depth=np.load(a.case/'depth_f32'/f'{i:06d}.npy')
            frame=NativeFrame(color,depth,stamp,stamp,stamp,i)
            slam.native_frame=frame
            slam.stationary_rotation=row['stationary_pose_constraint_during_startup']
            slam.suspend_loop_closure=row['slam'].get('normal_loop_queries_suspended',False)
            slam.allow_local_graph_optimization=bool(np.max(np.abs(row['receiver_applied_vw']))<.005)
            result=slam.step(adapter.aligned_depth_grid(frame));tracked+=int(result.tracked)
            reasons[result.reason]+=1;quality[slam.local_quality['status']]+=1
            f.write(json.dumps(dict(observation_time_s=stamp,estimated_pose_se2=result.pose.tolist(),
                tracking=dict(tracked=result.tracked,reason=result.reason,inliers=result.inliers,
                    depth_residual_m=result.depth_residual_m),slam=slam.diagnostics()))+'\n')
            if i%100==0:
                f.flush();print(json.dumps(dict(frames=i+1,tracked=tracked,wall_s=time.monotonic()-began)),flush=True)
    report=dict(scope='offline_RGBD_localization_replay_not_new_navigation',case=a.case.name,
        frames=len(rows),tracked=tracked,reasons=dict(reasons),local_quality=dict(quality),
        old_motion_and_sensor_sequence_fixed=True,GT_input=False,new_native_executions=0,
        elapsed_wall_s=time.monotonic()-began)
    (out/'completion.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
