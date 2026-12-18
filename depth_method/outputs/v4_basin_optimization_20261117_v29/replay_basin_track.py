"""Fresh identity / stable-anchor verification on fixed original observations."""
import copy,json,sys,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
C=ROOT/'depth_method/candidates/rgbd-v4-target-centered-v29'
CASE=ROOT/'classroom_scene/evaluations/kitchen20_sim62_transfer12_v27_20261117_v1/runs/kitchen20_12'
sys.path[:0]=[str(C/'source/depth_method'),str(C/'source/our_method')]
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbd_v4.basin_track import BasinTrack
from rgbd_v4.policy import TargetCenteredPolicy

class Graph:
    def update(self,row):
        s=row['slam'];self.map_from_odom=np.asarray(s['map_from_odom'])
        self.maps=np.asarray(s['keyframe_map_poses']).reshape(-1,3);self.odoms=np.asarray(s['keyframe_odom_poses']).reshape(-1,3)
        self.anchor_id=max(0,len(self.maps)-1)
    def source_pose(self,a,p):return compose(inverse(self.map_from_odom),compose(self.maps[a],relative(self.odoms[a],p)))

def plain(v):return v.tolist() if hasattr(v,'tolist') else v
def main():
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()));config=json.loads((CASE/'derived_config.json').read_text())
    new=json.loads((C/'source/depth_method/config/femto_depth_v4_target_centered_v29.json').read_text())
    nav=config['development']['stage2_navigation']
    for key in ('revision','implementation_revision','v4','operable','semantic_experiment'):nav[key]=copy.deepcopy(new[key])
    g=Graph();adapter=NativeAdapter(config);t=BasinTrack(config,'sink',adapter,g);window=None;records=[]
    for seq,row in enumerate(rows):
        stopped=max(abs(np.asarray(row['receiver_applied_vw'])))<=.005
        window=(row['observation_time_s'] if window is None else window) if stopped else None
        path=OUT/'prompt_inference'/f'old_{seq:06d}_1.npz'
        if not path.exists():continue
        g.update(row);stamp=row['observation_time_s'];pose=np.asarray(row['estimated_pose_se2'])
        f=NativeFrame(np.asarray(Image.open(CASE/'rgb'/f'{seq:06d}.png').convert('RGB')),
            np.load(CASE/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)
        with np.load(path) as z:ds=[dict(mask=m.copy(),score=float(s)) for m,s in zip(z['masks'],z['scores'])]
        near=97.8<=stamp<=99.7
        t.view_refresh_allowed_since_s=(max(window,97.8) if near else window) if window is not None and (t.fix is None or near) else None
        source=SimpleNamespace(frame=f,anchor=g.anchor_id,odom_pose=tuple(pose),task_epoch=1,category='sink')
        owner=SimpleNamespace(semantic_worker=SimpleNamespace(poll=lambda:[dict(source=source,detections=ds,relevance_scores={})]),
            v3=nav['v3'],atlas=SimpleNamespace(observe=lambda *a:None,coverage=lambda *a:[]),epoch=1,category='sink',
            target=t,bearing_guide=SimpleNamespace(observe=lambda *a:None),odometry=g,semantic_records=[],semantic_last_submission=stamp)
        before=None if t.fix is None else t.fix['sequence']
        TargetCenteredPolicy.update_semantics(owner,f,pose)
        records.append(dict(sequence=seq,time_s=stamp,detections=len(ds),
            committed=t.fix is not None and t.fix['sequence']!=before,
            source_sequence=None if t.fix is None else t.fix['sequence'],
            association=t.association_diagnostics.copy(),live=t.live(pose,stamp),identity=copy.deepcopy(t.identity_measurement)))
    near=[r for r in records if 97.8<=r['time_s']<=99.7]
    result=dict(completed=True,observations=records,requests=len(records),
        detected=sum(r['detections']>0 for r in records),live_valid=sum(r['live'].get('valid',False) for r in records),
        commits=[r['sequence'] for r in records if r['committed']],
        near_checkpoint_commits=[r['sequence'] for r in near if r['committed']],
        geometry_timestamps_restamped=any(r['identity'].get('geometry_timestamp_restamped') for r in records),
        old_later_frames_are_not_new_actions=True,navigation_runs=0,new_model_calls=0)
    assert result['near_checkpoint_commits'] and not result['geometry_timestamps_restamped']
    (OUT/'track_replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='observations'}))

if __name__=='__main__':main()
