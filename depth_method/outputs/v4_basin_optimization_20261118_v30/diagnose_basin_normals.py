"""Offline diagnostic: can the existing fitter use only measured basin pixels?

No output is supplied to v30. Static setup/true orientation is posthoc scoring.
The earlier perception-only heldout views become development data for this probe.
"""
import json,math,sys
from pathlib import Path
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
D29=OUT.with_name('v4_basin_optimization_20261117_v29')
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/runs/kitchen20_12'
sys.path[:0]=[str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v29/source/depth_method'),
              str(ROOT/'depth_method/candidates/rgbd-v4-target-centered-v29/source/our_method')]
from femto_dev.navigation import NativeFrame,NativeAdapter
from rgbdnav.contracts import base_from_optical,transform
from rgbdnav.planning import wrap
from rgbd_v4.edge_reference import fit_front_edges
from rgbd_v4.target import base_points

def main():
    read=lambda p:json.loads(p.read_text())
    cfg=read(CASE/'derived_config.json');adapter=NativeAdapter(cfg)
    plan=read(D29/'holdout_view_plan.json');center=np.asarray(plan['selected']['center'])
    expected=-float(np.load(CASE/'states_eval_only.npy')[0,4]);records=[]
    for index,view in enumerate(plan['views']):
        stem=f'{index:06d}';directory=D29/'holdout_rtx';pose=np.asarray(view['request']['selected_estimated_pose'])
        frame=NativeFrame(np.array(Image.open(directory/(stem+'.png')).convert('RGB')),
            np.load(directory/(stem+'.depth.npy')),0.,0.,0.,index)
        _,cloud,_,_,_,uv,inside=adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        with np.load(directory/(stem+'.masks.npz')) as z:mask=z['masks'][0]
        selected=transform(cloud,base_from_optical(cfg['camera']))[ids[mask[pixels[:,1],pixels[:,0]]]]
        models=fit_front_edges(selected,base_points(center[None,:],pose)[0],[0,0],
            cfg['development']['stage2_navigation']['operable'])
        clean=[]
        for model in models:
            yaw=wrap(pose[2]+model['yaw']);error=wrap(yaw-expected)
            clean.append(dict(map_yaw_rad=yaw,posthoc_error_deg=math.degrees(error),points=model['points'],
                span_m=model['span_m'],residual_m=model['residual_m'],score=model['score']))
        records.append(dict(label=view['label'],source_depth_points=len(selected),models=clean,
            best_within_five_deg=bool(clean and abs(clean[0]['posthoc_error_deg'])<=5)))
    output=dict(scope='Offline existing-fitter diagnosis; no runtime change or action',
        navigation_runs=0,model_calls=0,posthoc_expected_map_yaw_rad=expected,
        best_models_within_five_deg=sum(r['best_within_five_deg'] for r in records),records=records,
        GT_not_used_in_fitting=True,heldout_views_now_development_data_for_orientation=True)
    (OUT/'basin_normal_diagnosis.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output))

if __name__=='__main__':main()
