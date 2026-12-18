"""Manually reviewed image ROI is evaluation-only, never model/policy input."""
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from replay_local import OUT,ROOT,CASE,read,write,NativeFrame
from femto_dev.navigation import NativeAdapter

def main():
    run=CASE.parents[1]
    # Add a read-only composition wrapper solely for the existing USD audit.
    (OUT/'scene_input.usda').write_text('#usda 1.0\n(\n    subLayers = [@'+str(run/'scene_input.usda')+'@]\n)\n')
    (OUT/'scene_adaptation.json').write_bytes((run/'scene_adaptation.json').read_bytes())
    config=read(CASE/'derived_config.json');adapter=NativeAdapter(config);records=[]
    for stem in ('000000','000001'):
        rgb=np.asarray(Image.open(OUT/'static_rtx'/(stem+'.png')).convert('RGB'))
        depth=np.load(OUT/'static_rtx'/(stem+'.depth.npy'))
        frame=NativeFrame(rgb,depth,0.,0.,0.,int(stem))
        _,cloud,_,_,_,uv,inside=adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=uv[inside]
        # Both saved images were visually inspected: this small rectangle
        # lies on the black basin body and excludes the gray support frame.
        roi=[560,370,660,410]
        take=(pixels[:,0]>=roi[0])&(pixels[:,0]<roi[2])&(pixels[:,1]>=roi[1])&(pixels[:,1]<roi[3])
        points=cloud[ids[take]]
        records.append(dict(stem=stem,reviewed_RGB_rectangle=roi,registered_valid_depth_returns=len(points),
            median_depth_camera_z_m=None if not len(points) else float(np.median(points[:,2])),
            ROI_is_manual_diagnostic_only=True,provided_to_model_or_policy=False,
            visual_review='Basin body visibly present; material appearance consistent with original scene; no numerical BRDF acceptance'))
    write(OUT/'static_depth_review.json',dict(completed=True,records=records,
        policy_used_manual_ROI=False,manual_ROI_used_to_fabricate_detection=False,
        scope='Disambiguate RGB detection misses from absence of registered basin depth'))
    print(json.dumps(records))

if __name__=='__main__':main()
