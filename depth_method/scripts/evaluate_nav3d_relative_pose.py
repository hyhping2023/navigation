"""Post-navigation relative-pose evaluation; GT never enters navigation."""
import argparse
import json
from pathlib import Path
import numpy as np


def wrap(a):return np.arctan2(np.sin(a),np.cos(a))


def compose(a,b):
    c,s=np.cos(a[2]),np.sin(a[2])
    return np.array([a[0]+c*b[0]-s*b[1],a[1]+s*b[0]+c*b[1],wrap(a[2]+b[2])])


def relative(a,b):
    c,s=np.cos(a[2]),np.sin(a[2]);delta=np.asarray(b[:2])-a[:2]
    return np.array([c*delta[0]+s*delta[1],-s*delta[0]+c*delta[1],wrap(b[2]-a[2])])


def summary(values):
    values=np.asarray(values)
    return dict(count=len(values),median=float(np.median(values)),
        p95=float(np.percentile(values,95)),p99=float(np.percentile(values,99)),maximum=float(values.max()))


def evaluate(folder,trace=None,states_path=None):
    rows=[json.loads(s) for s in (trace or folder/'decisions.jsonl').read_text().splitlines()]
    states=np.load(states_path or folder/'states_eval_only.npy')
    truth={round(float(s[0]),6):np.array([s[1],s[2],s[4]]) for s in states}
    times=np.asarray([r['observation_time_s'] for r in rows]);results=[]
    for lag in [.5,1.,2.,5.,10.,30.]:
        errors=[]
        for j,current in enumerate(rows):
            i=int(np.searchsorted(times,times[j]-lag-1e-7))
            if i>=j or abs(times[j]-times[i]-lag)>1e-6:continue
            if round(times[j],6) not in truth or round(times[i],6) not in truth:continue
            old=rows[i];graph=current['slam'];anchor=max(0,old['slam']['keyframes']-1)
            if anchor>=len(graph['keyframe_map_poses']):continue
            old_map=compose(np.asarray(graph['keyframe_map_poses'][anchor]),
                relative(np.asarray(graph['keyframe_odom_poses'][anchor]),np.asarray(old['estimated_pose_se2'])))
            current_map=compose(np.asarray(graph['map_from_odom']),np.asarray(current['estimated_pose_se2']))
            estimated=relative(old_map,current_map)
            actual=relative(truth[round(times[i],6)],truth[round(times[j],6)])
            errors.append([np.linalg.norm(estimated[:2]-actual[:2]),abs(wrap(estimated[2]-actual[2]))])
        if errors:
            e=np.asarray(errors);results.append(dict(lag_s=lag,translation_m=summary(e[:,0]),yaw_rad=summary(e[:,1])))
    return dict(case=folder.name,source_to_current_relative_error=results,
        historical_source_pose='reexpressed_using_only_graph_available_at_current_frame')


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',action='append',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=dict(scope='post_navigation_relative_pose_quality_evaluation',GT_for_scoring_only=True,
        GT_or_future_measurements_input_to_policy=False,new_native_executions=0,
        empirical_development_errors_are_not_calibrated_safety_bounds=True,
        cases=[evaluate(folder.resolve()) for folder in a.case])
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
