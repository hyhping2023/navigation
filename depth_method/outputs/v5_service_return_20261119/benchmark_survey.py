"""Paired old/new survey requests on identical archived RGB using the pinned SAM."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

out = Path(__file__).resolve().parent
old = out.with_name('v5_memory_viewpoint_return_20261119')
base = out/'trial/frozen_source'
sys.path[:0] = [str(base/'depth_method'),str(base/'our_method')]
from femto_dev.navigation import NativeFrame
from femto_dev.semantics import StationSAM
from rgbd_v5.inventory import SharedFrameProcessor, survey, vocabulary

spec = importlib.util.spec_from_file_location('prior_inventory',old/'trial/frozen_source/depth_method/rgbd_v5/inventory.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
case = old/'trial/runs/kitchen20_12'
cfg = json.loads((case/'derived_config.json').read_text())
cfg['development']['stage2_navigation']['target_centered_mode'] = True
device = 3
torch.cuda.set_device(device)
torch.set_num_threads(2)
model = StationSAM(cfg,f'cuda:{device}')
shared = SharedFrameProcessor(model.model.processor)
model.model.processor = shared
prompts = vocabulary()['prompts']

def measured(sequence, optimized):
    rec = json.loads((case/'inference'/f'{sequence:06d}.receipt.json').read_text())
    rgb = np.asarray(Image.open(case/'rgb'/f'{sequence:06d}.png').convert('RGB'))
    frame = NativeFrame(rgb,None,rec['time_s'],rec['time_s'],rec['time_s'],sequence)
    torch.cuda.synchronize(device)
    start = perf_counter()
    detections,_ = model.detect_scene(frame,rec['category'])
    items = (survey(model.model,rgb,rec['category'],detections,prompts,shared.state) if optimized else
             prior.survey(model.model,rgb,rec['category'],detections,prompts))
    torch.cuda.synchronize(device)
    duration = perf_counter() - start
    shared.state = None
    fingerprint = [(d['label'],float(d['score']),hashlib.sha256(d['mask'].tobytes()).hexdigest()) for d in items]
    return duration, fingerprint

surveys=sorted(int(f.name.split('.')[0]) for f in (case/'inference').glob('*.receipt.json') if json.loads(f.read_text())['survey'])
seqs=[surveys[i] for i in np.linspace(0,len(surveys)-1,8,dtype=int)]
measured(seqs[0],False)
measured(seqs[0],True)
rows=[]
for i,seq in enumerate(seqs):
    results={mode:measured(seq,mode) for mode in ((False, True) if i%2==0 else (True,False))}
    rows.append(dict(sequence=seq,old_wall_s=results[False][0],new_wall_s=results[True][0],
                     same_labels_masks_scores=results[True][1]==results[False][1],instances=len(results[True][1])))
res=dict(rows=rows,old_median_s=float(np.median([r['old_wall_s'] for r in rows])),
         new_median_s=float(np.median([r['new_wall_s'] for r in rows])),
         scope='target and multi-category SAM only, same GPU and RGB, alternating order; independent of navigation')
(out/'survey_benchmark.json').write_text(json.dumps(res,indent=2)+'\n')
assert all(r['same_labels_masks_scores'] for r in rows)
print(json.dumps(res))
