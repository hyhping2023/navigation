"""Replay recorded SLAM graphs/depth causally through frozen and opt-in maps."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import argparse,hashlib,importlib.util,json,sys,time
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2];B=H.with_name('depth_v2_arrival_region_20261106_v18')
sys.path[:0]=[str(R/'depth_method'),str(R/'our_method')]
from rgbd_v2.full_height_map import FullHeightMap
from femto_dev.stage2_slam import compose,inverse,relative
from femto_dev.navigation import NativeAdapter,NativeFrame
spec=importlib.util.spec_from_file_location('rgbd_v2.recorded_original_full_height',H.with_name('depth_v2_runtime_latency_20261106_v1')/'final_checks/engineering_source_snapshot/depth_method/rgbd_v2/full_height_map.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
parser=argparse.ArgumentParser();parser.add_argument('--trial',type=int,action='append');parser.add_argument('--max-frames',type=int);parser.add_argument('--tag',default='full');a=parser.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Graph:
    def update(self,row):
        self.s=row['slam'];self.anchor_id=max(0,self.s['keyframes']-1);self.correction_revision=self.s['correction_revision']
    def source_pose(self,anchor,pose):
        if not self.s['keyframes']:return np.asarray(pose).copy()
        return compose(inverse(self.s['map_from_odom']),compose(self.s['keyframe_map_poses'][anchor],relative(self.s['keyframe_odom_poses'][anchor],pose)))
records=[];inputs={};began=time.perf_counter()
for trial in a.trial or [1,2,3]:
    folder=B/f'run_{trial:02d}/native/door_cold_start_09';rows=[json.loads(l) for l in (folder/'decisions.jsonl').read_text().splitlines()]
    if a.max_frames:rows=rows[:a.max_frames]
    c=json.loads((folder/'derived_config.json').read_text());c['development']['stage2_navigation']['depth_v2']['full_height_map']['compiled_depth_projection']=True;fast=deepcopy(c);fast['development']['stage2_navigation']['depth_v2']['full_height_map']['history_projection_workers']=4;two=deepcopy(fast);two['development']['stage2_navigation']['depth_v2']['full_height_map']['history_projection_workers']=2
    graph=Graph();graph.update(rows[0]);slow=original.FullHeightMap(c,graph);quick=FullHeightMap(fast,graph);double=FullHeightMap(two,graph);samples=[];native_checks=0
    adapter=NativeAdapter(c);rgb=c['development']['rgb'];dummy_rgb=np.zeros((rgb['height'],rgb['width'],3),np.uint8)
    inputs[str(folder/'decisions.jsonl')]=sha(folder/'decisions.jsonl');inputs[str(folder/'derived_config.json')]=sha(folder/'derived_config.json')
    for r in rows:
        if not r['tracking']['tracked']:continue
        graph.update(r);q=r['observation_sequence'];path=folder/'depth_f32'/f'{q:06d}.npy';depth=np.load(path);inputs[str(path)]=sha(path)
        stamp=r['observation_time_s']
        native=NativeFrame(dummy_rgb,depth,stamp,stamp,stamp,q)
        # Reuse the original circular FOV and measured self-return rejection.
        # The first audit incorrectly projected raw archive depth directly.
        filtered=adapter.project(native)[0]
        frame=SimpleNamespace(depth_m=filtered,time_s=stamp,sequence=q);pose=np.asarray(r['estimated_pose_se2'])
        times={};stats={}
        # Alternate order so the fast implementation is not always warmed by
        # the reference run. Disk reads and graph parsing are outside timing.
        order=[('old',slow),('two',double),('new',quick)];order=order[q%3:]+order[:q%3]
        for name,g in order:
            wall=time.perf_counter();cpu=time.process_time();stats[name]=g.integrate(frame,pose)
            times[name]=dict(wall_s=time.perf_counter()-wall,cpu_s=time.process_time()-cpu)
        for name in ['free_at','height_free_at','hit_at','occupied','hit_z']:
            if not np.array_equal(getattr(slow,name),getattr(quick,name),equal_nan=True) or not np.array_equal(getattr(slow,name),getattr(double,name),equal_nan=True):raise AssertionError((trial,q,name))
        assert slow.pose_budget==quick.pose_budget==double.pose_budget and slow.geometry_epoch==quick.geometry_epoch==double.geometry_epoch and slow.revision==quick.revision==double.revision
        assert stats['old']['retained_in_band_endpoint_pixels']==stats['new']['retained_in_band_endpoint_pixels']==stats['two']['retained_in_band_endpoint_pixels']
        p=folder/'maps'/f'{q:06d}.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                assert np.array_equal(slow.occupied[:,:,0],z['single_occupied']),(trial,q,'native_occupied')
                assert np.array_equal(slow.free_voxels()[:,:,0],z['single_free']),(trial,q,'native_free')
            native_checks+=1
        samples.append(dict(sequence=q,time_s=r['observation_time_s'],rebuild=slow.rebuilt_this_frame,retained_sources=len(slow.sources),old=times['old'],two=times['two'],new=times['new'],parallel_details=quick.history_projection_diagnostics))
        if q%100==0:print(json.dumps(dict(trial=trial,sequence=q,compared=len(samples),native_maps=native_checks)),flush=True)
    record=dict(trial=trial,frames=len(samples),native_snapshot_checks=native_checks,samples=samples,old_cache_bytes=slow.projection_cache_bytes,new_cache_bytes=quick.projection_cache_bytes,two_cache_bytes=double.projection_cache_bytes)
    records.append(record);(H/f'{a.tag}_paired_trial_{trial:02d}.json').write_text(json.dumps(record,indent=2)+'\n')
result=dict(passed=True,trials=records,inputs_sha256=inputs,new_native=0,new_models=0,GT_used=False,original_capture_and_source_ages_preserved=True,scope='Every replayed frame and original graph correction compared against immutable v18 map; raw saved occupancy/free snapshots checked independently. Component replay, no new navigation scores.',elapsed_wall_s=time.perf_counter()-began)
(H/f'{a.tag}_paired_map_replay.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,trials=len(records),frames=sum(x['frames'] for x in records),native_maps=sum(x['native_snapshot_checks'] for x in records))))
