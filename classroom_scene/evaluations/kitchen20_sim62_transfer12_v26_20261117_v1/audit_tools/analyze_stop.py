"""Measure same-frame mask/depth support without running a model or navigation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parents[1]
CASE=OUT/'runs/kitchen20_12'
sys.path[:0]=[str(CASE/'source_snapshot/depth_method'),str(CASE/'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from rgbd_v4.task_region import workarea_mask
from rgbd_v4.target import mask_bounds
from rgbdnav.contracts import transform,base_from_optical

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    config=read(CASE/'derived_config.json');adapter=NativeAdapter(config)
    rows=[json.loads(line) for line in (CASE/'decisions.jsonl').open()]
    views={}
    for row in rows:
        v=row['v4']['target_track'].get('latest_view')
        if v is not None:views.setdefault(v['sequence'],v)
    samples=[]
    for path in sorted((CASE/'inference').glob('*.receipt.json')):
        receipt=read(path);seq=receipt['sequence'];r=rows[seq]
        if not receipt['targets'] or r['stage']!=2:continue
        rgbp=CASE/'rgb'/f'{seq:06d}.png';depthp=CASE/'depth_f32'/f'{seq:06d}.npy'
        rgb=np.asarray(Image.open(rgbp).convert('RGB'));depth=np.load(depthp);t=r['observation_time_s']
        frame=NativeFrame(rgb,depth,t,t,t,seq)
        _,cloud,_,_,_,uv,inside=adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        base=transform(cloud,base_from_optical(config['camera']))
        with np.load(path.with_name(path.name.replace('.receipt.json','.response.npz'))) as response:
            detections=[]
            for mask,score in zip(response['masks'],response['scores']):
                bounds=mask_bounds(mask)
                filtered=workarea_mask(mask,receipt['category'])
                working_bounds=mask_bounds(filtered)
                selected=ids[filtered[pixels[:,1],pixels[:,0]]]
                points=base[selected];finite=points[np.isfinite(points).all(axis=1)]
                h,w=mask.shape;b=.03
                complete=bool(bounds and bounds['bounds'][0]>w*b and bounds['bounds'][2]<w-1-w*b and bounds['bounds'][1]>h*b and bounds['bounds'][3]<h-1-h*b)
                wb=None if working_bounds is None else working_bounds['bounds']
                working_complete=bool(wb and wb[0]>w*b and wb[2]<w-1-w*b and wb[1]>h*b and wb[3]<h-1-h*b)
                detections.append(dict(score=float(score),bounds=None if bounds is None else bounds['bounds'],complete_view=complete,raw_complete_view=complete,
                    workarea_bounds=wb,workarea_bounds_inside_border=working_complete,
                    valid_projected_depth_points=len(finite),required_depth_points=config['development']['stage2_navigation']['v4']['minimum_depth_points']))
        samples.append(dict(sequence=seq,time_s=t,category=receipt['category'],status=r['status'],command_vw=r['command_vw'],
            source_rgb_sha256=sha(rgbp),source_depth_sha256=sha(depthp),detections=detections,actual_view=views.get(seq)))
    complete=[s for s in samples if any(d['complete_view'] for d in s['detections'])]
    insufficient=[s for s in complete if all(not d['complete_view'] or d['valid_projected_depth_points']<d['required_depth_points'] for d in s['detections'])]
    commands=Counter('reverse' if r['command_vw'][0]<0 else 'forward' if r['command_vw'][0]>0 else 'turn' if r['command_vw'][1] else 'stop' for r in rows)
    result=dict(passed=True,scope='Archived same-frame observation measurement and factual status counts; no counterfactual navigation.',
        new_navigation_runs=0,model_calls=0,frames=len(rows),end_status=rows[-1]['status'],
        source_completed=any(r['terminal'] and r['status']=='arrived_rgbd_confirmed' and r['leg']==0 for r in rows),
        second_leg_started=any(r['leg']>0 for r in rows),commands=dict(commands),
        stage2_positive_observations=len(samples),complete_observations=len(complete),
        complete_without_minimum_metric_depth=len(insufficient),
        target_association_reasons=dict(Counter(r['v4']['target_track'].get('association',{}).get('reason') for r in rows)),
        evidence=samples,
        interpretation='Inspect complete-mask depth support and repeated waits. A stopped complete-view pair still needs valid metric depth. This analysis does not establish that a proposed correction would complete the task.')
    (OUT/'stop_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['evidence','target_association_reasons','interpretation']}))

if __name__=='__main__':main()
