"""Posthoc pose diagnostics with explicit sensor/30 Hz truth timestamp matching."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from evaluate_nav3d_relative_pose import evaluate,summary,wrap


def global_errors(rows,states):
    base=states[0,1:3];c,s=math.cos(states[0,4]),math.sin(states[0,4])
    truth=(states[:,1:3]-base)@np.array([[c,-s],[s,c]])
    indices=np.searchsorted(states[:,0],[r['observation_time_s'] for r in rows])
    indices=np.clip(indices,0,len(states)-1)
    previous=np.maximum(indices-1,0)
    stamps=np.asarray([r['observation_time_s'] for r in rows])
    indices=np.where(abs(states[previous,0]-stamps)<abs(states[indices,0]-stamps),previous,indices)
    if np.max(abs(states[indices,0]-stamps))>1/30+1e-7:raise ValueError('Missing contemporaneous truth samples')
    xy=[];yaw=[]
    for row,index in zip(rows,indices):
        pose=np.asarray(row['estimated_pose_se2']);m=np.asarray(row['slam']['map_from_odom'])
        c,s=math.cos(m[2]),math.sin(m[2])
        mapped=pose[:2]@np.array([[c,s],[-s,c]])+m[:2]
        xy.append(np.linalg.norm(mapped-truth[index]))
        yaw.append(abs(wrap(pose[2]+m[2]-(states[index,4]-states[0,4]))))
    return dict(translation_m=summary(xy),yaw_rad=summary(yaw),final_translation_m=float(xy[-1]),
        maximum_timestamp_difference_s=float(np.max(abs(states[indices,0]-stamps))),
        correspondence='nearest contemporaneous simulation truth timestamp, not frame array index')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--trace',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();rows=[json.loads(line) for line in (args.trace or args.case/'decisions.jsonl').read_text().splitlines()]
    report=evaluate(args.case,args.trace)
    report.update(global_pose_error=global_errors(rows,np.load(args.case/'states_eval_only.npy')),
        GT_for_evaluation_only=True,GT_input_to_navigation=False,new_native_executions=0,
        empirical_errors_are_not_calibrated_safety_bounds=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['global_pose_error']),flush=True)


if __name__=='__main__':main()
