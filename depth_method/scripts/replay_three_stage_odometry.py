"""Causal diagnostic of current odometry on a previous native recording.

No motor actuation, target coordinates or GT pose is supplied to the estimator.
This is not a navigation execution or navigation score.
"""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.three_stage import NativeMotionOdometry


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    ds=[json.loads(s) for s in (a.case/'decisions.jsonl').read_text().splitlines()];c=json.loads((a.case/'derived_config.json').read_text())
    adapter=NativeAdapter(c);vo=NativeMotionOdometry(c,adapter);rows=[]
    for i,d in enumerate(ds):
        t=d['observation_time_s'];z=np.asarray(Image.open(a.case/'depth_mm'/f'{i:06d}.png'),np.float32)/1000;z[z==0]=np.nan
        frame=NativeFrame(np.asarray(Image.open(a.case/'rgb'/f'{i:06d}.png').convert('RGB')),z,t,t,t,i)
        vo.native_frame=frame;vo.stationary_rotation=d['stationary_pose_constraint_during_startup'];r=vo.step(adapter.aligned_depth_grid(frame))
        rows.append(dict(sequence=i,tracked=r.tracked,reason=r.reason,inliers=r.inliers,pose=r.pose.tolist()))
    result=dict(scope='offline_causal_localization_diagnostic_not_navigation',source=str(a.case),frames=len(rows),tracked=sum(r['tracked'] for r in rows),original_tracked=sum(d['tracking']['tracked'] for d in ds),reasons=dict(Counter(r['reason'] for r in rows)),rows=rows,GT_or_commands_used_for_pose=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':main()
