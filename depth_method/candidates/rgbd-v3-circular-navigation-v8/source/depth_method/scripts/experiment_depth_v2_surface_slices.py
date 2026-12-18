"""Same-input map components and causal replay; never a new navigation score."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method'),str(ROOT/'depth_method/scripts')]
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.plane_navigation import TwoPlaneMap
from rgbd_v2.surface_slices import REVISION
from rgbd_v2.validation import stats, freeze_sources, protected_assets
from run_depth_v2_two_plane import LoggedGraph

SOURCE=ROOT/'depth_method/outputs/depth_v2_optimization_20261103_v1/run_v8/native'
PROFILES={
    'baseline':'femto_depth_v2_target_entry_v2.json',
    'equivalent':'femto_depth_v2_surface_equivalent_points_v1.json',
    'contours':'femto_depth_v2_surface_contours_v1.json'}


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def filtered_depth(path,config):
    d=np.load(path).copy();cam=config['camera'];v,u=np.indices(d.shape)
    circle=((u+.5-cam['width']/2)**2+(v+.5-cam['height']/2)**2)<=(cam['width']/2)**2
    own=np.load(ROOT/'depth_method'/config['development']['self_depth_template'])
    match=np.isfinite(own)&np.isfinite(d)&(abs(own-d)<=config['development']['self_depth_match_tolerance_m'])
    d[~circle|match]=np.nan
    return d


def components(output,samples=12,repeats=3):
    configs={name:load_nav3d(ROOT/'depth_method/config'/profile) for name,profile in PROFILES.items()}
    results=[];sources={};times={k:[] for k in configs}
    for case in ['door_cold_start_05','workarea_random_cold_start_06']:
        folder=SOURCE/case;records=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
        rows=[records[i] for i in np.linspace(0,len(records)-1,samples,dtype=int)]
        for row in rows:
            seq=row['observation_sequence'];path=folder/'depth_f32'/f'{seq:06d}.npy'
            sources[str(path.relative_to(ROOT))]=sha(path)
            d=filtered_depth(path,configs['baseline']);pose=np.asarray(row['estimated_pose_se2'])
            maps={};timing={k:[] for k in configs}
            # Fresh maps avoid cross-variant cache benefits; rotate order.
            for repeat in range(repeats):
                order=list(configs);order=order[repeat%3:]+order[:repeat%3]
                for name in order:
                    g=TwoPlaneMap(configs[name]);f=SimpleNamespace(depth_m=d,time_s=row['observation_time_s'],sequence=seq)
                    began=perf_counter();g.integrate(f,pose);elapsed=perf_counter()-began
                    timing[name].append(elapsed);times[name].append(elapsed)
                    if repeat==0:maps[name]=g
            old,equivalent,new=[maps[k] for k in ['baseline','equivalent','contours']]
            assert np.array_equal(old.occupied,equivalent.occupied) and np.array_equal(old.free_at,equivalent.free_at)
            assert np.all(new.occupied[old.occupied]) and np.array_equal(old.free_at,new.free_at)
            extra=new.occupied&~old.occupied
            results.append(dict(case=case,sequence=seq,time_s=row['observation_time_s'],
                valid_depth_pixels=int(np.isfinite(d).sum()),
                occupied_cells=[int(old.occupied[:,:,k].sum()) for k in range(2)],
                added_occupied_cells=[int(extra[:,:,k].sum()) for k in range(2)],
                added_over_prior_free=[int((extra&old.free_voxels())[:,:,k].sum()) for k in range(2)],
                segments=new.stats['surface_cut_segments'],
                timings={k:stats(v) for k,v in timing.items()},
                equivalent_map_equal=True,original_hits_retained=True,free_ray_evidence_equal=True))
            if seq in {rows[0]['observation_sequence'],rows[len(rows)//2]['observation_sequence'],rows[-1]['observation_sequence']}:
                np.savez_compressed(output/f'{case}_{seq:06d}.npz',origin=old.origin,resolution=old.resolution,
                    pose=pose,heights=old.z,baseline_occupied=old.occupied,baseline_free=old.free_voxels(),
                    contours_occupied=new.occupied,contours_free=new.free_voxels())
        print(json.dumps(dict(case=case,component_frames=len(rows))),flush=True)
    result=dict(scope='same_recorded_frames_component_not_navigation',samples=results,
        timings={k:stats(v) for k,v in times.items()},source_frames=len(results),repeats=repeats,
        free_evidence_changed=False,new_native_runs=0)
    write(output/'components.json',result);write(output/'input_sha256.json',sources)
    return result


def replay(output,case,end=None):
    folder=SOURCE/case;records=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
    if end is not None:records=[r for r in records if r['observation_sequence']<=end]
    graph=LoggedGraph();configs={k:load_nav3d(ROOT/'depth_method/config'/v) for k,v in PROFILES.items()}
    maps={k:TwoPlaneMap(c,graph) for k,c in configs.items()};times={k:[] for k in maps}
    rebuild={k:[] for k in maps};rows=[];sources={}
    for record in records:
        graph.update(record['slam'])
        if not record['tracking']['tracked']:continue
        seq=record['observation_sequence'];path=folder/'depth_f32'/f'{seq:06d}.npy'
        sources[str(path.relative_to(ROOT))]=sha(path)
        frame=SimpleNamespace(depth_m=filtered_depth(path,configs['baseline']),time_s=record['observation_time_s'],sequence=seq)
        pose=np.asarray(record['estimated_pose_se2']);order=list(maps);order=order[seq%3:]+order[:seq%3]
        for k in order:
            began=perf_counter();maps[k].integrate(frame,pose);elapsed=perf_counter()-began;times[k].append(elapsed)
            if maps[k].rebuilt_this_frame:rebuild[k].append(elapsed)
        old,equivalent,new=[maps[k] for k in ['baseline','equivalent','contours']]
        assert np.array_equal(old.occupied,equivalent.occupied) and np.array_equal(old.free_at,equivalent.free_at)
        assert np.all(new.occupied[old.occupied]) and np.array_equal(old.free_at,new.free_at)
        if seq%100==0:
            rows.append(dict(sequence=seq,geometry_epoch=old.geometry_epoch,
                original_occupied=int(old.occupied.sum()),added_occupied=int((new.occupied&~old.occupied).sum())))
            print(json.dumps(dict(case=case,frames=len(times['baseline']),epoch=old.geometry_epoch)),flush=True)
    result=dict(scope='causal_same_input_mapping_not_navigation',case=case,frames=len(times['baseline']),
        last_sequence=records[-1]['observation_sequence'],timings={k:stats(v) for k,v in times.items()},
        rebuild_timings={k:(stats(v) if v else None) for k,v in rebuild.items()},checkpoints=rows,
        equivalent_equal_every_frame=True,original_hits_retained_every_frame=True,
        free_ray_evidence_equal_every_frame=True,new_native_runs=0)
    write(output/f'{case}_replay.json',result);write(output/f'{case}_input_sha256.json',sources)
    np.savez_compressed(output/f'{case}_final.npz',origin=old.origin,resolution=old.resolution,pose=pose,
        baseline_occupied=old.occupied,baseline_free=old.free_voxels(),
        contours_occupied=new.occupied,contours_free=new.free_voxels())
    return result


def synthetic(output):
    """Analytic box/floor returns; ground truth is evaluation-only geometry."""
    cases={
        'floor_only':[],
        'near_wall':[[[1.111,-.513,0.],[1.161,.513,1.1]]],
        'far_wall':[[[2.711,-.913,0.],[2.761,.913,1.1]]],
        'thin_post':[[[1.511,.137,0.],[1.531,.157,1.1]]],
        'low_base_only':[[[1.211,-.313,0.],[1.511,.313,.22]]],
        'above_both_planes':[[[1.411,-.513,.72],[1.911,.513,.78]]],
        'door_gap':[[[1.711,-.913,0.],[1.761,-.303,1.1]],[[1.711,.303,0.],[1.761,.913,1.1]]],
        'occlusion_edge':[[[.911,-.613,0.],[.961,-.113,1.1]],[[2.111,-.913,0.],[2.161,.913,1.1]]],
    }
    configs={k:load_nav3d(ROOT/'depth_method/config'/v) for k,v in PROFILES.items()}
    results=[]
    variants=[(name,boxes,np.zeros(3)) for name,boxes in cases.items()]
    variants += [(name+'_rotated_grid',boxes,np.array([.013,.017,.37])) for name,boxes in cases.items()]
    for name,boxes,pose in variants:
        g=TwoPlaneMap(configs['baseline']);r=g.base_ray;o=g.camera_origin
        d=np.divide(-o[2],r[:,:,2],out=np.full(r.shape[:2],np.inf),where=r[:,:,2]<0)
        for low,high in boxes:
            enter=np.full(d.shape,-np.inf);leave=np.full(d.shape,np.inf);valid=np.ones(d.shape,bool)
            for axis in range(3):
                moving=abs(r[:,:,axis])>1e-14
                valid &= moving|((o[axis]>=low[axis])&(o[axis]<=high[axis]))
                a=np.divide(low[axis]-o[axis],r[:,:,axis],out=np.full(d.shape,-np.inf),where=moving)
                b=np.divide(high[axis]-o[axis],r[:,:,axis],out=np.full(d.shape,np.inf),where=moving)
                enter=np.maximum(enter,np.minimum(a,b));leave=np.minimum(leave,np.maximum(a,b))
            visible=valid&(enter>0)&(enter<=leave);d[visible]=np.minimum(d[visible],enter[visible])
        v,u=np.indices(d.shape);d[((u+.5-256)**2+(v+.5-256)**2)>256**2]=np.nan
        frame=SimpleNamespace(depth_m=d.astype(np.float32),time_s=0.,sequence=0)
        maps={k:TwoPlaneMap(c) for k,c in configs.items()}
        for m in maps.values():m.integrate(frame,pose)
        truth=np.zeros_like(g.occupied)
        from femto_dev.stage2_body import clip_rectangle
        co,si=np.cos(pose[2]),np.sin(pose[2]);rotation=np.array([[co,-si],[si,co]])
        for low,high in boxes:
            polygon=np.array([[low[0],low[1]],[high[0],low[1]],[high[0],high[1]],[low[0],high[1]]])@rotation.T+pose[:2]
            first=np.floor((polygon.min(axis=0)-g.origin)/g.resolution).astype(int)
            last=np.floor((polygon.max(axis=0)-g.origin)/g.resolution).astype(int)
            cells=[]
            for xx in range(max(0,first[0]),min(g.size,last[0]+1)):
                for yy in range(max(0,first[1]),min(g.size,last[1]+1)):
                    corner=g.origin+np.array([xx,yy])*g.resolution
                    if len(clip_rectangle(polygon,corner,corner+g.resolution)):cells.append((xx,yy))
            for layer,height in enumerate(g.z):
                if low[2]<=height<=high[2] and cells:
                    ids=np.asarray(cells);truth[ids[:,0],ids[:,1],layer]=True
        row=dict(case=name,geometry=boxes,pose=pose.tolist(),variants={})
        for variant,m in maps.items():
            row['variants'][variant]=dict(occupied_cells=int(m.occupied.sum()),
                outside_analytic_obstacle_cells=int((m.occupied&~truth).sum()))
            assert not (m.occupied&~truth).any(),(name,variant)
        assert np.all(maps['contours'].occupied[maps['baseline'].occupied])
        assert np.array_equal(maps['equivalent'].occupied,maps['baseline'].occupied)
        results.append(row)
        np.savez_compressed(output/f'synthetic_{name}.npz',origin=g.origin,resolution=g.resolution,
            heights=g.z,analytic_obstacles=truth,baseline_occupied=maps['baseline'].occupied,
            contours_occupied=maps['contours'].occupied,depth=d)
    result=dict(scope='analytic_nominal_geometry_only_not_sensor_or_navigation_accuracy',
        cases=results,passed=True,new_native_runs=0)
    write(output/'synthetic.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['components','replay','synthetic'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--samples',type=int,default=12)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--case',default='door_cold_start_05')
    p.add_argument('--end',type=int);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    write(a.output/'protected_before.json',protected_assets());freeze_sources(a.output)
    if a.mode=='components':result=components(a.output,a.samples,a.repeats)
    elif a.mode=='synthetic':result=synthetic(a.output)
    else:result=replay(a.output,a.case,a.end)
    write(a.output/'result.json',result);write(a.output/'protected_after.json',protected_assets())


if __name__=='__main__':main()
