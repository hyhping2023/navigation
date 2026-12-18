"""Prepare depth-v2, run explicit shadow experiments, or audit causal RGB-D."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.validation import geometry_preflight,geometric_benchmark,protected_assets,freeze_sources


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def replay_case(folder,output,end_sequence,extend_height=False,full_v2_map=False):
    """Only prior/current measured frames and logged causal SLAM estimates."""
    from PIL import Image
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from femto_dev.stage2_evidence import PersistentEvidenceMap
    from femto_dev.stage2_slam import compose,inverse,relative
    from rgbd_v2.legacy_adapter import DepthV2Checker
    from rgbd_v2.projection import measured_returns
    from rgbd_v2.voxel_index import OccupiedVoxelIndex
    from rgbd_v2.diagnostics import export_layers
    folder=folder.resolve();rows=[json.loads(l) for l in (folder/'decisions.jsonl').read_text().splitlines()]
    if not 0<=end_sequence<len(rows):raise ValueError('End sequence outside archived case')
    config=json.loads((folder/'derived_config.json').read_text())
    if extend_height:config['mapping']['z_min_m']=0.
    map_class=PersistentEvidenceMap
    if full_v2_map:
        from rgbd_v2.evidence_map import DepthV2EvidenceMap
        map_class=DepthV2EvidenceMap
        config['development']['stage2_navigation']['evidence']['local_history_queries']=True
        config['development']['stage2_navigation']['evidence']['query_local_current_frame_free']=True
        config['mapping']['obstacle_pixel_stride']=1
    write(output/'actual_config.json',config)
    class Graph:
        correction_revision=0;anchor_id=0
        def update(self,data):
            self.correction_revision=data['correction_revision']
            self.maps=np.asarray(data['keyframe_map_poses']);self.odoms=np.asarray(data['keyframe_odom_poses'])
            self.map_from_odom=np.asarray(data['map_from_odom']);self.anchor_id=max(0,len(self.maps)-1)
        def source_pose(self,anchor,pose):
            return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
    graph=Graph();grid=map_class(config,graph);adapter=NativeAdapter(config)
    checker=DepthV2Checker(grid,dict(backend_mode='full',require_full_padded_height=True,heading_bins=64))
    inputs={};began=perf_counter();valid_frames=0
    for i,row in enumerate(rows[:end_sequence+1]):
        graph.update(row['slam'])
        if not row['tracking']['tracked']:continue
        zpath=folder/'depth_f32'/f'{i:06d}.npy';rgbpath=folder/'rgb'/f'{i:06d}.png'
        inputs[str(zpath.relative_to(folder))]=hashlib.sha256(zpath.read_bytes()).hexdigest()
        inputs[str(rgbpath.relative_to(folder))]=hashlib.sha256(rgbpath.read_bytes()).hexdigest()
        raw=NativeFrame(np.asarray(Image.open(rgbpath).convert('RGB')),np.load(zpath),
                        row['observation_time_s'],row['observation_time_s'],row['observation_time_s'],i)
        pose=np.asarray(row['estimated_pose_se2']);grid.integrate(adapter.aligned_depth_grid(raw),pose)
        valid_frames+=1
        if i%50==0:print(json.dumps(dict(replay_source_frame=i,full_v2_occupancy=full_v2_map)),flush=True)
    row=rows[end_sequence]
    if not row['tracking']['tracked']:raise ValueError('Final replay query requires valid tracked frame')
    checker.anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
    query_started=perf_counter();report=checker.assess(pose);query_s=perf_counter()-query_started
    missing=np.asarray(report['missing_xyz']).reshape(-1,3)
    if not np.isclose(grid.pose_budget,row['map']['pose_budget_m'],atol=1e-8):
        raise AssertionError('Causal pose-budget reconstruction differs from logged input')
    points,error,coverage=measured_returns(raw,adapter,pose,config)
    started=perf_counter();index=OccupiedVoxelIndex(.05);keys=index.add_returns(raw.sequence,points,error)
    coverage.update(occupied_voxels=len(keys),compression_ratio=len(points)/max(1,len(keys)),
                    occupied_index_wall_s=perf_counter()-started)
    checker.sync();np.savez_compressed(output/'layers.npz',**export_layers(checker.layers))
    result=dict(scope='causal_original_RGBD_geometry_audit_not_native_navigation',
        source_case=str(folder),end_sequence=end_sequence,source_frames=valid_frames,
        storage_extended_downward_as_unknown=extend_height,new_prior=False,
        full_v2_occupancy=full_v2_map,
        geometry=geometry_preflight(config),body_query=checker.diagnostic(report),
        query_wall_s=query_s,missing_below_original_map=int((missing[:,2]<.05).sum()),
        source_coverage=coverage,inputs_sha256=inputs,future_or_GT_policy_input=False,
        elapsed_wall_s=perf_counter()-began,new_native_runs=0)
    write(output/'causal_replay.json',result)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['preflight','benchmark','replay','prepare','native','audit'],default='preflight')
    p.add_argument('--config',type=Path,default=ROOT/'depth_method/config/femto_depth_v2_dev_v1.json')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--case',type=Path)
    p.add_argument('--end-sequence',type=int,default=181);p.add_argument('--extend-map-lower-bound',action='store_true')
    p.add_argument('--full-v2-map',action='store_true')
    p.add_argument('--gpus',default='0,5');p.add_argument('--semantic-gpu',type=int,default=7)
    p.add_argument('--duration',type=float,default=120.);p.add_argument('--repeats',type=int,default=5)
    a=p.parse_args();output=a.output.resolve()
    if a.mode in ('native','audit'):
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from run_nav3d_development import native,audit
        if a.mode=='audit':audit(output);return
        experiment=json.loads((output/'experiment.json').read_text())
        frozen=output/'frozen_source'/experiment['config'];config=load_nav3d(frozen)
        settings=config['development']['stage2_navigation']['depth_v2']
        preflight=geometry_preflight(config)
        if settings['backend_mode'] not in ('off','shadow') and not preflight['passed']:
            write(output/'native_preflight_rejection.json',preflight)
            raise SystemExit('Native full v2 requires measured coverage of the complete padded height')
        native(output,[int(x) for x in a.gpus.split(',')],a.semantic_gpu);return
    if a.mode=='prepare':
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from run_nav3d_development import prepare
        prepare(output,['workarea_random_cold_start_06','door_cold_start_05'],a.duration,a.config.resolve())
        config=load_nav3d(a.config)
        write(output/'v2_geometry_preflight.json',geometry_preflight(config))
        experiment=json.loads((output/'experiment.json').read_text())
        mode=config['development']['stage2_navigation']['depth_v2']['backend_mode']
        experiment.update(v2_backend_mode=mode,
                          scope='depth_v2_explicit_shadow_with_legacy_motion_authority' if mode in ('off','shadow') else 'depth_v2_full_strict_geometry_development',
                          full_v2_native_navigation=mode not in ('off','shadow'))
        write(output/'experiment.json',experiment);return
    output.mkdir(parents=True,exist_ok=False)
    freeze_sources(output)
    assets=protected_assets();write(output/'protected_before.json',assets)
    if not assets['passed']:raise RuntimeError('Protected asset mismatch')
    config=load_nav3d(a.config);write(output/('requested_config.json' if a.mode=='replay' else 'actual_config.json'),config)
    if a.mode=='preflight':
        result=geometry_preflight(config);write(output/'geometry_audit.json',result)
    elif a.mode=='benchmark':
        if a.repeats<5:raise ValueError('Use at least five controlled repeats')
        result=geometric_benchmark(config,a.repeats);write(output/'benchmark.json',result)
    else:
        if a.case is None:raise ValueError('Archived case path required')
        result=replay_case(a.case,output,a.end_sequence,a.extend_map_lower_bound,a.full_v2_map)
    write(output/'protected_after.json',protected_assets())
    summary={k:v for k,v in result.items() if k not in ('inputs_sha256','conservative_or_refined_differences','body_query')}
    if 'body_query' in result:summary['body_query']={k:v for k,v in result['body_query'].items() if k not in ('missing_xyz','occupied_xyz')}
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
