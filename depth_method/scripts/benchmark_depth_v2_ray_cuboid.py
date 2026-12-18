"""Paired single-observation mapping benchmark, identical archived inputs."""
import argparse,copy,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    prepared=a.prepared.resolve();root=Path(__file__).resolve().parents[2];sys.path[:0]=[str(prepared/'frozen_source/depth_method'),str(prepared/'frozen_source/our_method')]
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from rgbd_v2.full_height_map import FullHeightMap,apply_contract
    from rgbd_v2 import ray_cuboid
    from rgbdnav.contracts import pose_matrix
    profile=json.loads((prepared/'frozen_source/depth_method/config/femto_depth_v2_full_height_ray_v2.json').read_text())
    results=[];equivalence=[]
    for name in ['door_cold_start_05','station_transfer_continuous_session_01']:
        folder=root/'depth_method/outputs/depth_v2_full_height_20261104_v1/run_v1/native'/name
        old_config=json.loads((folder/'derived_config.json').read_text());new_config=copy.deepcopy(old_config)
        new_config['development']['stage2_navigation']['depth_v2']['full_height_map']=profile['depth_v2']['full_height_map'];new_config['development']['stage2_navigation']['depth_v2']['require_full_padded_height']=False;apply_contract(new_config)
        adapter=NativeAdapter(old_config);rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
        for sample,seq in enumerate([0,100,len(rows)-1]):
            d=np.load(folder/'depth_f32'/f'{seq:06d}.npy');rgb=np.asarray(Image.open(folder/'rgb'/f'{seq:06d}.png').convert('RGB'));r=rows[seq];t=r['observation_time_s'];pose=np.asarray(r['estimated_pose_se2'])
            frame=adapter.aligned_depth_grid(NativeFrame(rgb,d,t,t,t,seq))
            for repeat in range(2):
                order=[('old_volume',old_config),('new_ray',new_config)]
                if (sample+repeat)%2:order.reverse()
                item=dict(case=name,sequence=seq,repeat=repeat,order=[o[0] for o in order])
                for label,c in order:
                    g=FullHeightMap(c);start=time.perf_counter();stats=g.integrate(frame,pose);item[label+'_ms']=(time.perf_counter()-start)*1000;item[label+'_free']=stats['free_cells'];item[label+'_hit']=stats['occupied_cells']
                results.append(item)
            # Exact full-resolution fast/fallback comparison on the same ray geometry.
            g=FullHeightMap(new_config);args=(frame.depth_m,g.camera,pose_matrix(pose)@g.extrinsic,g.band,g.p['integration_max_depth_m'],g.origin,g.resolution,g.size)
            fast=ray_cuboid.project(*args);original=ray_cuboid.raster_segments
            try:
                ray_cuboid.raster_segments=lambda *args:original(*args,accelerated=False)
                slow=ray_cuboid.project(*args)
            finally:ray_cuboid.raster_segments=original
            equal=all(np.array_equal(x,y) for x,y in zip(fast,slow));equivalence.append(dict(case=name,sequence=seq,exact_equal=equal));assert equal
    summary={label:dict(p50_ms=float(np.median([x[label+'_ms'] for x in results])),p95_ms=float(np.percentile([x[label+'_ms'] for x in results],95))) for label in ['old_volume','new_ray']}
    report=dict(scope='paired_identical_single_observation_map_updates_only',samples=results,summary=summary,compiled_numpy_full_resolution_equivalence=equivalence,cache_hits_allowed=False,compile_and_constructor_in_timing=False,graph_rebuild_in_timing=False,new_native_runs=0,end_to_end_speed_claim=False)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
