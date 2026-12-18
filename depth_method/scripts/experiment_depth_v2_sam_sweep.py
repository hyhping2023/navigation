"""Actual SAM prompt/threshold component comparison on fixed archived RGB.

The output does not authorize motion or establish segmentation accuracy.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'depth_method'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,default=6);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    import torch
    from femto_dev.semantics import StationSAM
    from femto_dev.three_stage import load_three_stage
    torch.cuda.set_device(a.gpu);torch.set_num_threads(2)
    config=load_three_stage();config['perception']['threshold']=.25
    model=StationSAM(config,f'cuda:{a.gpu}').model
    root=ROOT/'depth_method/outputs/depth_v2_two_plane_full36_20261102_v1/run_v1/native'
    specifications=[('door_cold_start_05','board',[0,150,250,275,285,290,295,300,305,310,315,320,350,400,445,450,455,460,465,500,600,800]),
        ('workarea_random_cold_start_06','board',[0,50,100,105,110,115,120,125,150,250,400,600]),
        ('desk_random_cold_start_03','sink',[0,20,40,100,200,400,600,800])]
    prompts={'board':['cutting board','chopping board','wooden cutting board'],
             'sink':['sink','washbasin','kitchen sink']}
    records=[];began=time.monotonic()
    for name,category,sequences in specifications:
        for seq in sequences:
            source=root/name/'rgb'/f'{seq:06d}.png';rgb=np.asarray(Image.open(source).convert('RGB'))
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                state=model.processor.set_image(Image.fromarray(rgb))
                for j,prompt in enumerate(prompts[category]):
                    started=time.monotonic();items=model._decode(model.processor.set_text_prompt(state=state,prompt=prompt),rgb.shape[:2]);torch.cuda.synchronize(a.gpu)
                    stem=f'{name}_{seq:06d}_p{j}'
                    masks=np.stack([d['mask'] for d in items]) if items else np.empty((0,*rgb.shape[:2]),bool)
                    scores=np.array([d['score'] for d in items]);np.savez_compressed(a.output/(stem+'.npz'),masks=masks,scores=scores)
                    record=dict(case=name,category=category,sequence=seq,prompt=prompt,rgb_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        scores=scores.tolist(),areas=[int(m.sum()) for m in masks],counts={str(t):int((scores>=t).sum()) for t in [.25,.35,.45,.55]},
                        cropped=[bool(m[0].any()or m[-1].any()or m[:,0].any()or m[:,-1].any()) for m in masks],wall_s=time.monotonic()-started,mask_file=stem+'.npz')
                    records.append(record)
            print(json.dumps(dict(case=name,sequence=seq,completed_frames=len(records)//3,elapsed_s=round(time.monotonic()-began,1))),flush=True)
    summary=dict(scope='same_archived_RGB_actual_SAM_component_sweep_not_navigation',model=model.receipt,gpu=a.gpu,
        frames=sum(len(s[2]) for s in specifications),prompt_queries=len(records),thresholds=[.25,.35,.45,.55],
        actual_native_executions=0,manual_ground_truth_segmentation_available=False,accuracy_claim=False,records=records,elapsed_s=time.monotonic()-began)
    (a.output/'receipt.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(completed=True,frames=summary['frames'],queries=len(records))),flush=True)


if __name__=='__main__':main()
