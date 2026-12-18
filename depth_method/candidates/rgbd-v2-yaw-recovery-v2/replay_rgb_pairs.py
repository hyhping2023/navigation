"""Exercise RGB-only pivot measurement on saved real sensor pairs; no motion."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

CANDIDATE=Path(__file__).resolve().parent;ROOT=CANDIDATE.parents[2]
sys.path[:0]=[str(CANDIDATE/'source/depth_method'),str(CANDIDATE/'source/our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import KeyframeSLAM


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    folder=ROOT/'classroom_scene/evaluations/kitchen20_yaw_recovery_20261108_v2/runs/kitchen20_03/native/kitchen20_03'
    config=json.loads((folder/'derived_config.json').read_text())
    config['development']['stage2_navigation']=json.loads((CANDIDATE/'source/depth_method/config/femto_depth_v2_yaw_recovery_v2.json').read_text())
    rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    def frame(i):
        t=rows[i]['observation_time_s']
        return NativeFrame(np.array(Image.open(folder/'rgb'/f'{i:06d}.png')),np.load(folder/'depth_f32'/f'{i:06d}.npy'),t,t,t,i)
    results=[]
    for i in range(145,154):
        adapter=NativeAdapter(config);odo=KeyframeSLAM(config,adapter);odo.stationary_rotation=True
        old=frame(i-1);now=frame(i);odo.native_frame=old
        odo.aligned_depth_current=adapter.aligned_depth_grid(old).depth_m
        points,desc=odo.native_features();odo.store_reference(points,desc,old.time_s,odo.feature_pixels)
        odo.native_frame=now;aligned=adapter.aligned_depth_grid(now)
        fit=odo.stationary_rgb_yaw(aligned,old.time_s,odo.p['max_yaw_rate_rad_s']*(now.time_s-old.time_s)+odo.p['rotation_slack_rad'])
        results.append(dict(sequence=i,time_s=now.time_s,old_time_s=old.time_s,accepted=fit is not None,
            yaw_rad=fit[0] if fit else None,inliers=fit[1] if fit else 0,diagnostic=fit[2] if fit else None))
    # Evaluation-only state is opened after every RGB fit is complete.
    states=np.load(folder/'states_eval_only.npy')
    for row in results:
        actual=[states[np.argmin(abs(states[:,0]-t)),4] for t in (row['old_time_s'],row['time_s'])]
        delta=actual[1]-actual[0]
        row['true_delta_rad_evaluation_only']=float(np.arctan2(np.sin(delta),np.cos(delta)))
        if row['accepted']:
            difference=row['yaw_rad']-delta
            row['error_deg_evaluation_only']=float(abs(np.degrees(np.arctan2(np.sin(difference),np.cos(difference)))))
    args.output.write_text(json.dumps(dict(scope='saved_sensor_RGB_pivot_pairs_only',new_navigation_runs=0,
        policy_or_map_modified=False,evaluation_poses_opened_after_all_fits=True,results=results),indent=2)+'\n')
    print(json.dumps(dict(pairs=len(results),accepted=sum(r['accepted'] for r in results),
        maximum_error_deg=max((r.get('error_deg_evaluation_only',0.) for r in results),default=None))))


if __name__=='__main__':main()
