"""Synchronous current-RGB inference transport over the shared experiment folder.

No simulator state enters requests. The simulator clock is paused while waiting;
this transport does not establish real-time deployment performance.
"""
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image


class Detections(list):
    """The async v4 worker returns this list together with its exact SemanticSource."""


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
            'rgb_name':stem.name+'.png', 'survey':getattr(frame, 'survey', False)}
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
            if bool(data['survey_performed'].item()) != request['survey']:
                raise ValueError('Survey response does not match its request')
            detections = Detections(detections)
            detections.inventory = None
            if request['survey']:
                labels, masks, scores = data['survey_labels'], data['survey_masks'], data['survey_scores']
                if len(labels) != len(masks) or len(labels) != len(scores):
                    raise ValueError('Incomplete survey response')
                detections.inventory = [dict(label=str(label), mask=mask, score=float(score))
                                        for label, mask, score in zip(labels, masks, scores)]
        self.calls+=1;self.wall_seconds+=time.perf_counter()-began
        self.last=dict(sequence=frame.sequence,time_s=frame.time_s,targets=len(detections),surfaces=len(self.last_surfaces),
            scores=[d['score'] for d in detections])
        return detections

