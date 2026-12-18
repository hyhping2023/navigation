"""Bounded diagnostic prompt comparison; preserved v28 baseline is unchanged."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
PRE=OUT.with_name('v4_basin_local_20261117_v28')
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v27'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/runs/kitchen20_12'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.semantics import StationSAM

PROMPTS=['sink basin','black container','plastic basin']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')

def main():
    import torch,cv2
    torch.cuda.set_device(5);torch.set_num_threads(2);cv2.setNumThreads(1)
    prior=json.loads((PRE/'inference_validation.json').read_text())
    inputs=[dict(id=f'old_{r["sequence"]:06d}',rgb=str(CASE/'rgb'/f'{r["sequence"]:06d}.png'),
        scope='old_sink',sequence=r['sequence']) for r in prior['records']]
    inputs += [dict(id=f'static_{i:06d}',rgb=str(PRE/'static_rtx'/f'{i:06d}.png'),scope='old_static') for i in range(2)]
    inputs += [dict(id=f'context_{i:06d}',rgb=str(CASE/'rgb'/f'{i:06d}.png'),scope='context_review',sequence=i)
        for i in (0,100,200,300,400,500,600,700)]
    for item in inputs:item['rgb_sha256']=sha(Path(item['rgb']))
    write(OUT/'experiment_plan.json',dict(
        authorization='User /goal continuous optimization, relaxing rules permitted, retain true obstacles and body collision checks',
        prompt_comparison=PROMPTS,threshold=.45,inputs=inputs,encoded_images=len(inputs),
        text_prompt_decodes=len(inputs)*len(PROMPTS),
        no_water_faucet_or_frame_pairing=True,
        stages=['bounded prompt/depth comparison','freeze candidate and validate unseen static poses',
            'three predeclared local physics closed loops with fixed configuration',
            'original case12 continuous board-to-sink closed loop after local stability'],
        local_stability_criterion=dict(runs=3,required_arrivals=3,obstacle_contacts=0,
            horizontal_center_tolerance=.05,gap_m=[.15,.30],stopped_s=.5,
            same_frozen_configuration=True),
        original_front_alignment_score_separate=True,old_failed_results_preserved=True))
    config=json.loads((CASE/'derived_config.json').read_text());model=StationSAM(config,'cuda:5')
    write(OUT/'model_receipt.json',dict(model.model.receipt,gpu=5,process_id=os.getpid(),
        prompts=PROMPTS,image_encoding_shared_between_prompts=True))
    dest=OUT/'prompt_inference';dest.mkdir(exist_ok=False);records=[];start=time.monotonic()
    for item in inputs:
        rgb=np.asarray(Image.open(item['rgb']).convert('RGB'));record=dict(item,prompts={})
        with model.model.torch.inference_mode(),model.model.torch.autocast('cuda',dtype=model.model.torch.bfloat16):
            state=model.model.processor.set_image(Image.fromarray(rgb))
            for j,prompt in enumerate(PROMPTS):
                found=model.model._decode(model.model.processor.set_text_prompt(state=state,prompt=prompt),rgb.shape[:2])
                masks=np.stack([d['mask'] for d in found]) if found else np.empty((0,*rgb.shape[:2]),bool)
                np.savez_compressed(dest/f'{item["id"]}_{j}.npz',masks=masks,scores=np.array([d['score'] for d in found]))
                record['prompts'][prompt]=dict(targets=len(found),scores=[float(d['score']) for d in found])
        records.append(record);write(OUT/'prompt_progress.json',dict(completed=len(records),total=len(inputs),last=record))
        print(json.dumps(dict(id=item['id'],prompts=record['prompts'])),flush=True)
    write(OUT/'prompt_results.json',dict(completed=True,records=records,image_encodings=len(inputs),
        text_prompt_decodes=len(inputs)*len(PROMPTS),elapsed_s=time.monotonic()-start,navigation_runs=0,
        baseline_v28_unchanged=True))

if __name__=='__main__':main()
