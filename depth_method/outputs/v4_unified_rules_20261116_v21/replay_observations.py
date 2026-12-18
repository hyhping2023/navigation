"""Causal archived-input tracker comparison, not a counterfactual navigation run."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
CANDIDATE=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v21'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_20261116_v2/runs/kitchen20_12'
sys.path[:0]=[str(CANDIDATE/'source/depth_method'),str(CANDIDATE/'source/our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.task_region import RegionTrack
from rgbd_v4.associated_surface import SurfaceRegionTrack as ViewRegionTrack

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise TypeError(type(v).__name__)

class LoggedGraph:
    def update(self,data):
        self.map_from_odom=np.asarray(data['map_from_odom'])
        self.maps=np.asarray(data['keyframe_map_poses']).reshape(-1,3)
        self.odoms=np.asarray(data['keyframe_odom_poses']).reshape(-1,3)
        self.anchor_id=max(0,len(self.maps)-1)
    def source_pose(self,anchor,pose):
        return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))

def main():
    config=read(CASE/'derived_config.json')
    rows=[json.loads(line) for line in (CASE/'decisions.jsonl').open()]
    graph=LoggedGraph();adapter=NativeAdapter(config)
    original=RegionTrack(config,'sink',adapter,graph)
    fresh=ViewRegionTrack(config,'sink',adapter,graph)
    legacy=ViewRegionTrack(config,'sink',adapter,graph)
    inputs={};observations=[];stationary=None
    receipts={int(p.stem.split('.')[0]):read(p) for p in (CASE/'inference').glob('*.receipt.json')}
    for i,row in enumerate(rows):
        stopped=np.max(np.abs(row['receiver_applied_vw']))<=.005
        stationary=(row['observation_time_s'] if stationary is None else stationary) if stopped else None
        receipt=receipts.get(i)
        if receipt is None or receipt['category']!='sink':continue
        graph.update(row['slam'])
        rgbp=CASE/'rgb'/f'{i:06d}.png';depthp=CASE/'depth_f32'/f'{i:06d}.npy'
        responsep=CASE/'inference'/f'{i:06d}.response.npz'
        for p in (rgbp,depthp,responsep):inputs[str(p.relative_to(ROOT))]=sha(p)
        rgb=np.asarray(Image.open(rgbp).convert('RGB'));depth=np.load(depthp)
        stamp=row['observation_time_s'];frame=NativeFrame(rgb,depth,stamp,stamp,stamp,i)
        with np.load(responsep) as response:
            detections=[dict(mask=m.copy(),score=float(s)) for m,s in zip(response['masks'],response['scores'])]
            for k,e in enumerate(json.loads(str(response['identity_evidence_json'].item()))):
                if e is not None:detections[k].update(identity_evidence=e,identity_part_mask=response['identity_part_masks'][k].copy())
        pose=np.asarray(row['estimated_pose_se2'])
        orientation=row['v4']['stage2_orientation']
        since=(orientation.get('observe_since_s') if orientation is not None else stationary) if stopped else None
        item=dict(sequence=i,time_s=stamp,stopped=bool(stopped),window_s=since,targets=len(detections))
        for name,track in [('v17',original),('v21_fresh',fresh),('v21_legacy_prefix',legacy)]:
            track.view_refresh_allowed_since_s=since
            accepted=track.update_native(frame,pose,detections)
            item[name]=dict(accepted=accepted,association=track.association_diagnostics.copy(),
                source_sequence=None if track.fix is None else track.fix['sequence'],
                center=None if track.center() is None else track.center().tolist(),
                region_updates=track.region_updates)
        if i==804:
            assert original.fix is not None and not original.fix['horizontal_complete']
            assert fresh.fix is None and fresh.region is None
            for field in ('fix','source','region','mask_center','complete_anchor'):
                setattr(legacy,field,copy.deepcopy(getattr(original,field)))
            item['legacy_prefix_injection']='Copy the recorded old cropped reference at source 804; probe only.'
        observations.append(item)
    accepted={name:[r['sequence'] for r in observations if r[name]['accepted']] for name in ('v17','v21_fresh','v21_legacy_prefix')}
    assert accepted['v17']==[804]
    assert accepted['v21_fresh'] and accepted['v21_legacy_prefix']
    result=dict(passed=True,scope='Tracker-only replay of original observations and estimated poses in source order',
        limitations='Policy changes would change subsequent poses/images; this is not a full closed-loop result.',
        navigation_runs=0,model_calls=0,ground_truth_used=False,inputs_sha256=inputs,
        configuration=str(CASE/'derived_config.json'),configuration_sha256=sha(CASE/'derived_config.json'),
        decisions_sha256=sha(CASE/'decisions.jsonl'),observations=len(observations),
        accepted_sequences=accepted,details=observations)
    (OUT/'observation_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
    print(json.dumps(dict(passed=True,observations=len(observations),accepted_sequences=accepted)))

if __name__=='__main__':main()
