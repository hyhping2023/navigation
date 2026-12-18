"""Project earlier real fridge measurements into the actual later view."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

out = Path(__file__).resolve().parent
root = out.parents[2]
case = root/'classroom_scene/evaluations/kitchen20_sim62_transfer12_fridge_v37_20261118_v1/runs/kitchen20_12'
if __name__ == '__main__':
    sys.path[:0] = [str(case/'source_snapshot/depth_method'), str(case/'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter, NativeFrame, depth_surface_samples
from femto_dev.stage2_slam import compose, inverse, relative
from rgbd_v4.associated_surface import SurfaceMeasurement
from rgbd_v4.edge_reference import fit_front_edges
from rgbd_v4.target import base_points, world_points
from rgbd_v4.approach import measured_gap
from rgbdnav.contracts import base_from_optical, transform

class Graph:
    def read(self, row):
        g = row['slam']
        self.maps = np.asarray(g['keyframe_map_poses'])
        self.odoms = np.asarray(g['keyframe_odom_poses'])
        self.frame = np.asarray(g['map_from_odom'])
        self.anchor_id = len(self.maps)-1

    def source_pose(self, anchor, pose):
        return compose(inverse(self.frame), compose(self.maps[anchor], relative(self.odoms[anchor], pose)))

def frame(seq):
    stamp = seq/10
    rgb = np.asarray(Image.open(case/'rgb'/f'{seq:06d}.png').convert('RGB'))
    return NativeFrame(rgb, np.load(case/'depth_f32'/f'{seq:06d}.npy'),stamp,stamp,stamp,seq)

def detections(seq):
    with np.load(case/'inference'/f'{seq:06d}.response.npz') as stored:
        return [dict(mask=mask, score=float(score)) for mask,score in zip(stored['masks'],stored['scores'])]

def main():
    cfg=json.loads((case/'derived_config.json').read_text())
    op=cfg['development']['stage2_navigation']['operable']
    v4=cfg['development']['stage2_navigation']['v4']
    rows=list(map(json.loads,(case/'decisions.jsonl').open()))
    a=NativeAdapter(cfg); graph=Graph(); result=[]
    extrinsic=base_from_optical(cfg['camera'])
    sources=[]
    for seq in [2225,2260]:
        graph.read(rows[seq])
        m=SurfaceMeasurement(cfg,'fridge',a,graph)
        pose=np.array(rows[seq]['estimated_pose_se2'])
        assert m.update_native(frame(seq),pose,detections(seq))
        sources.append((seq,m.surface_source,m.source,m.fix))
    for seq in [2365,2366,2370,2380,2443]:
        graph.read(rows[seq])
        pose=np.array(rows[seq]['estimated_pose_se2'])
        f=frame(seq)
        depth, cloud, *_=a.project(f)
        current=transform(cloud,extrinsic); current=current[np.isfinite(current).all(axis=1)]
        normal_samples,_=depth_surface_samples(depth,cfg['camera'],extrinsic,stride=1)
        for source_seq,ss,src,fix in sources:
            def project(points, s):
                return base_points(world_points(points,graph.source_pose(s['anchor'],s['pose'])),pose)
            center=project(src['point'][None,:],src)[0]
            tree=cKDTree(project(ss['points'],ss))
            raw=current[np.isfinite(tree.query(current,distance_upper_bound=op['region_update_limit_m'])[0])]
            normal=normal_samples[np.isfinite(tree.query(normal_samples,distance_upper_bound=op['region_update_limit_m'])[0])]
            model=fit_front_edges(normal,center,[0.,0.],op)
            gap=measured_gap(f,a,cfg,dict(point_base=center))
            result.append(dict(sequence=seq,source_sequence=source_seq,points=len(ss['points']),
                         matched_raw=len(raw),matched_surface=len(normal),fit=len(model),
                         center_base=center.tolist(), gap=gap,
                         best_model=None if not model else {k:v for k,v in model[0].items() if np.isscalar(v)}))
    print(json.dumps(dict(max_local_age=op['local_entry_reference_max_s'],tag=v4['transit_memory_s'],
           distance=op['region_update_limit_m'],matches=result),indent=2))
if __name__=='__main__':
    main()
