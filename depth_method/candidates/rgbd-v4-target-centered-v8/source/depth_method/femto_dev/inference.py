"""Synchronous current-RGB inference transport over the shared experiment folder.

No simulator state enters requests. The simulator clock is paused while waiting;
this transport does not establish real-time deployment performance.
"""
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image


class FileSemanticDetector:
    def __init__(self,folder,timeout_s=180):
        self.folder=Path(folder);self.folder.mkdir(exist_ok=True)
        self.timeout_s=timeout_s;self.calls=0;self.wall_seconds=0.;self.last=None
        self.last_surfaces=[]
        self.last_relevance_scores={}
        self.last_identity_landmarks=[]

    def detect(self,frame,category):
        stem=self.folder/f'{frame.sequence:06d}'
        Image.fromarray(frame.rgb).save(str(stem)+'.png',compress_level=1)
        request={'sequence':frame.sequence,'time_s':frame.time_s,'category':category,
            'rgb_name':stem.name+'.png'}
        temporary=Path(str(stem)+'.tmp');temporary.write_text(json.dumps(request))
        temporary.replace(str(stem)+'.request.json')
        began=time.perf_counter();reply=Path(str(stem)+'.response.npz')
        while not reply.exists():
            failure=Path(str(stem)+'.error.json')
            if failure.exists():raise RuntimeError(failure.read_text())
            if time.perf_counter()-began>self.timeout_s:raise TimeoutError('Current RGB semantic inference timed out')
            time.sleep(.02)
        with np.load(reply) as data:
            self.last_relevance_scores={}
            if 'relevance_scores' in data:
                categories=[str(x) for x in data['relevance_categories']]
                values=np.asarray(data['relevance_scores'],float)
                if values.shape!=(len(categories),3) or not np.isfinite(values).all():
                    raise ValueError('Invalid source image/text relevance')
                self.last_relevance_scores=dict(zip(categories,values.tolist()))
            self.last_identity_landmarks=[]
            if 'identity_landmark_masks' in data:
                if len(data['identity_landmark_masks'])!=len(data['identity_landmark_scores']):
                    raise ValueError('Identity landmark count mismatch')
                self.last_identity_landmarks=[dict(mask=m,score=float(s),label='faucet')
                    for m,s in zip(data['identity_landmark_masks'],data['identity_landmark_scores'])]
            self.last_surfaces=[dict(mask=m,score=float(s)) for m,s in zip(data['surface_masks'],data['surface_scores'])]
            detections=[dict(mask=mask,score=float(score),surfaces=[dict(mask=m,score=float(s))
                for m,s in zip(data['surface_masks'],data['surface_scores'])])
                for mask,score in zip(data['masks'],data['scores'])]
            if 'identity_evidence_json' in data:
                evidence=json.loads(str(data['identity_evidence_json'].item()))
                if len(evidence)!=len(detections):raise ValueError('Target identity metadata count mismatch')
                for i,item in enumerate(evidence):
                    if item is not None:
                        detections[i].update(identity_evidence=item,identity_part_mask=data['identity_part_masks'][i])
            # Context can nominate a place to inspect, never a target or its
            # docking facade. Keep the two pools separate at the transport.
            if 'context_masks' in data:
                self.last_surfaces += [dict(mask=m,score=float(s),search_only=True)
                    for m,s in zip(data['context_masks'],data['context_scores'])]
        self.calls+=1;self.wall_seconds+=time.perf_counter()-began
        self.last=dict(sequence=frame.sequence,time_s=frame.time_s,targets=len(detections),surfaces=len(self.last_surfaces),
            scores=[d['score'] for d in detections])
        return detections


def save_map_snapshot(policy,path,sequence):
    grid=policy.grid;known,occupied=grid.layers()
    fresh=grid.time-grid.free_at<=grid.p['free_age_s']
    # Every height must be proved before the 2D free projection becomes green.
    fix=policy.target.fix
    np.savez_compressed(path,sequence=sequence,pose=policy.odometry.pose,
        target_center=np.array([]) if fix is None else fix['center'],
        target_surface=np.array([]) if fix is None else fix.get('surface',np.array([])),
        target_normal=np.array([]) if fix is None else fix.get('normal',np.array([])),
        target_category=policy.category,target_time_s=np.nan if fix is None else fix['time_s'],
        target_confirmed=policy.target.confirmed(grid.time),
        prior_anchor=np.array([]) if policy.checker.anchor is None else policy.checker.anchor,
        origin=grid.origin,resolution=grid.resolution,z=grid.z,
        occupied_ijk=np.column_stack(np.nonzero(grid.occupied)).astype(np.int16),
        observed_free_fraction=fresh.mean(axis=2).astype(np.float16),
        full_height_free=known,occupied_2d=occupied,
        observed_height_fraction=(np.isfinite(grid.free_at)|grid.occupied).mean(axis=2).astype(np.float16),
        time_s=grid.time,goal=np.array([]) if policy.target.fix is None else policy.target.goal())
