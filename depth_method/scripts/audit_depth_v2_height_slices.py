"""Causal, original-RGBD replay of measured-height slicing; no actuators."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
from time import perf_counter
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeAdapter,NativeFrame
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.validation import geometry_preflight,protected_assets,freeze_sources
from rgbd_v2.diagnostics import export_layers
from rgbd_v2.slice_support import observed_support
from audit_depth_v2_traversability import RecordedGraph


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a)+'\n')


def run(source,output,profile):
    output.mkdir(parents=True,exist_ok=False);frozen=freeze_sources(output)
    for path in [Path(__file__).resolve(),ROOT/'depth_method/scripts/audit_depth_v2_traversability.py']:
        name=path.relative_to(ROOT);target=output/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target);frozen[str(name)]=sha(path)
    write(output/'source_sha256.json',frozen)
    write(output/'protected_before.json',protected_assets())
    candidate=load_nav3d(profile);write(output/'geometry_preflight.json',geometry_preflight(candidate))
    cases=[];inputs={str(profile.relative_to(ROOT)):sha(profile)}
    for name in ['door_cold_start_05','workarea_random_cold_start_06']:
        folder=source/'native'/name;target=output/name;target.mkdir()
        c=json.loads((folder/'derived_config.json').read_text())
        # Counterfactual new geometry on the original causal measurements. The
        # original estimated poses, intrinsics and depth errors are retained.
        c['robot']['collision_boxes_base']=deepcopy(candidate['robot']['collision_boxes_base'])
        c['development']['stage2_navigation']['depth_v2']=deepcopy(candidate['development']['stage2_navigation']['depth_v2'])
        c['mapping']['z_min_m']=candidate['mapping']['z_min_m']
        c['mapping']['obstacle_pixel_stride']=1
        write(target/'replay_config.json',c)
        rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
        rows=[r for r in rows if r['tracking']['tracked']]
        selected={0,len(rows)//2,len(rows)-1};graph=RecordedGraph();g=DepthV2EvidenceMap(c,graph)
        adapter=NativeAdapter(c);checker=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2'])
        snapshots=[];integration=[];began=perf_counter()
        for path in [folder/'derived_config.json',folder/'decisions.jsonl']:inputs[str(path.relative_to(ROOT))]=sha(path)
        for ordinal,row in enumerate(rows):
            seq=row['observation_sequence'];stamp=row['observation_time_s'];graph.update(row['slam'])
            rp=folder/'rgb'/f'{seq:06d}.png';dp=folder/'depth_f32'/f'{seq:06d}.npy'
            for p in [rp,dp]:inputs[str(p.relative_to(ROOT))]=sha(p)
            raw=NativeFrame(np.asarray(Image.open(rp).convert('RGB')),np.load(dp),stamp,stamp,stamp,seq)
            aligned=adapter.aligned_depth_grid(raw);pose=np.asarray(row['estimated_pose_se2'])
            start=perf_counter();g.integrate(aligned,pose);integration.append(perf_counter()-start)
            if ordinal%10==0:print(json.dumps(dict(case=name,processed=ordinal+1,sequence=seq,wall_s=perf_counter()-began,slices=g.height_slices.stats())),flush=True)
            if ordinal not in selected:continue
            checker.anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
            start=perf_counter();checker.sync();build_time=perf_counter()-start
            report=checker.assess(pose);export=export_layers(checker.layers)
            parts=[];sequence_parts=[]
            for chunk in g.height_slices.chunks:
                p=chunk['points'];k=np.floor((p-g.height_slices.origin)/g.height_slices.resolution).astype(int)
                good=((k>=0)&(k<np.array(g.occupied.shape))).all(1)
                good[good]=g.occupied[tuple(k[good].T)]
                parts.append(p[good]);sequence_parts.append(np.full(good.sum(),chunk['sequence'],np.uint32))
            points=np.concatenate(parts) if parts else np.empty((0,3));point_sequences=np.concatenate(sequence_parts) if parts else np.empty(0,np.uint32)
            xy=np.floor((points[:,:2]-g.origin)/g.resolution).astype(np.uint16)
            # Independent point-membership oracle; neither voxel bounds nor
            # the slice index's projection implementation are reused here.
            comparisons=[]
            for i,b in enumerate(checker.body.boxes):
                low,high=checker.body.z_bounds(b);wanted=np.zeros(g.occupied.shape[:2],bool)
                choose=(points[:,2]>=low)&(points[:,2]<=high);wanted[tuple(xy[choose].T)]=True
                actual=checker.layers.layers[i][2]
                assert np.array_equal(wanted,actual),'Original-coordinate projection mismatch'
                zlo=g.p['z_min_m']+np.arange(len(g.z))*g.z_resolution;zhi=zlo+g.z_resolution
                coarse=g.occupied[:,:,(zhi>=low-1e-12)&(zlo<=high+1e-12)].any(2)
                comparisons.append(dict(layer=b.name,height_m=[low,high],original_point_oracle_passed=True,
                    coarse_occupied_columns=int(coarse.sum()),measured_columns=int(actual.sum()),
                    uncertainty_only_columns=int(checker.layers.snapshot.height_slices[i]['uncertain'].sum()),
                    coarse_columns_without_measured_slice_points=int((coarse&~actual).sum())))
            # Compact exact arbitrary-slice data: XY index + original float64 Z.
            # Deduplicate only identical XY/Z pairs, preserving an original source.
            order=np.lexsort((points[:,2],xy[:,1],xy[:,0]));xy=xy[order];zs=points[order,2];sq=point_sequences[order]
            first=np.r_[True,(xy[1:]!=xy[:-1]).any(1)|(zs[1:]!=zs[:-1])]
            current=g.height_slices.chunks[-1]['points']
            _,ids=np.unique(np.floor(current/.01).astype(int),axis=0,return_index=True)
            snapshot_file=target/f'{seq:06d}.npz'
            np.savez_compressed(snapshot_file,**export,slice_xy=xy[first],slice_z=zs[first],slice_sequence=sq[first],
                display_points=current[ids],pose=pose,prior_anchor=np.array([]) if checker.anchor is None else checker.anchor,
                occupied_ijk=np.column_stack(np.nonzero(g.occupied)),sequence=np.array(seq),time_s=np.array(stamp),
                geometry_epoch=np.array(g.geometry_epoch),map_revision=np.array(g.revision))
            info=dict(sequence=seq,time_s=stamp,file=str(snapshot_file.relative_to(output)),
                projection_checks=comparisons,query=checker.diagnostic(report),slice_stats=g.height_slices.stats(),
                layer_build_s=build_time,arbitrary_slice_unique_xy_z_points=int(first.sum()),
                ground_observations=dict(g.observed_ground.latest),
                observed_support=observed_support(g.height_slices,checker.body,pose,g.occupied),
                raw_rgb=str(rp.relative_to(ROOT)),raw_depth=str(dp.relative_to(ROOT)))
            # Same snapshot, unchanged occupancy: cache-only component timing.
            timings=[]
            for _ in range(5):
                start=perf_counter()
                for b in checker.body.boxes:g.height_slices.project(*checker.body.z_bounds(b),g.occupied)
                timings.append(perf_counter()-start)
            info['cached_two_layer_projection_s']=timings
            snapshots.append(info);write(target/f'{seq:06d}.json',info)
        cases.append(dict(case=name,processed_original_frames=len(rows),snapshots=snapshots,
            integration_s=integration,wall_s=perf_counter()-began,
            maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        del checker,g
    result=dict(scope='causal_original_RGBD_replay_counterfactual_nominal_20mm_height_slicing',
        original_capture_geometry_mm=60,replay_nominal_base_clearance_mm=20,native_executions=0,
        ground_truth_used=False,prior_expanded=False,depth_error_shrunk=False,
        source=str(source.relative_to(ROOT)),config=str(profile.relative_to(ROOT)),cases=cases,
        inputs_sha256=inputs,protected_after=protected_assets(),
        navigation_success_not_evaluated=True,ground_support_not_certified=True)
    write(output/'audit.json',result);print(json.dumps(dict(done=True,output=str(output),cases=len(cases))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'depth_method/outputs/depth_v2_system_20261101_v1/native_round_v2')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--config',type=Path,default=ROOT/'depth_method/config/femto_depth_v2_height_slices_v1.json')
    a=p.parse_args();run(a.source.resolve(),a.output.resolve(),a.config.resolve())
