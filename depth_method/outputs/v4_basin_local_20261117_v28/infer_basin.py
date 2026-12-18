"""One fixed basin prompt on every archived v27 sink request; no new motion."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PARENT = ROOT / 'depth_method/candidates/rgbd-v4-target-centered-v27'
RUN = ROOT / 'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1'
CASE = RUN / 'runs/kitchen20_12'
sys.path[:0] = [str(PARENT/'source/depth_method'), str(PARENT/'source/our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.semantics import StationSAM

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())
def write(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n')

def main():
    import torch
    import cv2
    torch.cuda.set_device(5)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows = list(map(json.loads, (CASE/'decisions.jsonl').open()))
    selected = [r for r in rows if r['goal_category']=='sink' and
                (CASE/'inference'/f"{r['observation_sequence']:06d}.request.json").exists()]
    assert len(selected)==77
    protected = {str((PARENT/'source'/n).relative_to(ROOT)): sha(PARENT/'source'/n)
                 for n in read(PARENT/'source_sha256.json')}
    for p in (ROOT/'AGENTS.md', ROOT/'classroom_scene/current_evaluation.json',
              PARENT/'source_sha256.json', PARENT/'release.json', RUN/'index.html',
              RUN/'delivery_receipt.json', CASE/'derived_config.json', CASE/'decisions.jsonl'):
        protected[str(p.relative_to(ROOT))]=sha(p)
    write(OUT/'protected_before.json', protected)
    write(OUT/'experiment_plan.json', dict(
        scope='Offline local perception / causal-map planning / native lease probes; no new closed loop',
        baseline='v27', prototype='basin-local-v28-experiment-only',
        target_prompt='sink basin', source_sequences=[r['observation_sequence'] for r in selected],
        model_requests=len(selected), threshold_unchanged=True,
        comparison='faucet / basin crossed with front-dependent / radial front-free planning',
        checkpoints=[788, 990, 1020, 1050, 1080],
        native_and_map_safety_unchanged=True, new_navigation_runs=0,
        old_future_observations_are_not_new_action_outcomes=True,
        prompt_search_or_automatic_retry=False))
    config=read(CASE/'derived_config.json')
    config['development']['stage2_navigation']['semantic_experiment'] = dict(
        enabled=True, target_prompts={'sink':['sink basin']}, sink_parts={'enabled':False})
    config['development']['stage2_navigation']['target_centered_mode']=True
    write(OUT/'semantic_config.json', config['development']['stage2_navigation']['semantic_experiment'])
    model=StationSAM(config, 'cuda:5')
    write(OUT/'model_receipt.json', dict(model.model.receipt, gpu=5, prompt='sink basin',
        process_id=os.getpid(), historical_masks_reused=False, RGB_only_model_input=True))
    folder=OUT/'inference'; folder.mkdir(exist_ok=False)
    records=[];inputs={};began=time.monotonic()
    for r in selected:
        seq=r['observation_sequence']; stamp=r['observation_time_s']
        image=CASE/'rgb'/f'{seq:06d}.png';inputs[str(image.relative_to(ROOT))]=sha(image)
        rgb=np.asarray(Image.open(image).convert('RGB'))
        frame=NativeFrame(rgb,None,stamp,stamp,stamp,seq)
        torch.cuda.synchronize(5);start=time.perf_counter()
        targets=model.detect(frame,'sink');torch.cuda.synchronize(5)
        elapsed=time.perf_counter()-start
        np.savez_compressed(folder/f'{seq:06d}.npz',
            masks=np.stack([d['mask'] for d in targets]) if targets else np.empty((0,*rgb.shape[:2]),bool),
            scores=np.array([d['score'] for d in targets]))
        record=dict(sequence=seq,time_s=stamp,targets=len(targets),
            scores=[float(d['score']) for d in targets],model_wall_s=elapsed,boxes=[])
        for d in targets:
            y,x=np.nonzero(d['mask'])
            record['boxes'].append([int(x.min()),int(y.min()),int(x.max()),int(y.max())])
        records.append(record)
        write(OUT/'inference_progress.json',dict(completed=len(records),total=len(selected),last=record))
        print(json.dumps(record),flush=True)
    write(OUT/'inference_validation.json',dict(completed=True,requests=len(records),
        images_with_detection=sum(bool(r['targets']) for r in records),records=records,
        inputs_sha256=inputs,wall_seconds=time.monotonic()-began,
        navigation_runs=0,prompt='sink basin',threshold=config['perception']['threshold']))

if __name__=='__main__':main()
