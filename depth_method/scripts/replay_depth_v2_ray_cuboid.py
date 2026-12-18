"""New ray map on immutable old trajectories; no new policy execution or scores."""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]

def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    folder=a.case.resolve();prepared=a.prepared.resolve();output=a.output.resolve();output.mkdir(parents=True,exist_ok=False);(output/'maps').mkdir()
    sys.path[:0]=[str(prepared/'frozen_source/depth_method'),str(prepared/'frozen_source/our_method')]
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from femto_dev.stage2_slam import compose,inverse,relative
    from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker,apply_contract
    from rgbd_v2.ray_cuboid import REVISION
    from rgbd_v2.planner_adapter import RoutePlannerAdapter
    class Graph:
        correction_revision=0;anchor_id=0
        def update(self,data):
            self.correction_revision=data['correction_revision'];self.map_from_odom=np.asarray(data['map_from_odom']);self.maps=np.asarray(data['keyframe_map_poses']).reshape(-1,3);self.odoms=np.asarray(data['keyframe_odom_poses']).reshape(-1,3);self.anchor_id=max(0,len(self.maps)-1)
        def source_pose(self,anchor,pose):return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))
    config=json.loads((folder/'derived_config.json').read_text());old_config=copy.deepcopy(config)
    profile=json.loads((prepared/'frozen_source/depth_method/config/femto_depth_v2_full_height_ray_v2.json').read_text())
    nav=config['development']['stage2_navigation'];nav['revision']=REVISION
    nav['depth_v2']['full_height_map']=profile['depth_v2']['full_height_map'];nav['depth_v2']['require_full_padded_height']=False
    apply_contract(config);write(output/'derived_config.json',config)
    graph=Graph();grid=FullHeightMap(config,graph);checker=FullHeightChecker(grid,nav['depth_v2']);adapter=NativeAdapter(config)
    rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
    snapshots={int(path.stem):path for path in (folder/'maps').glob('*.npz')}
    first2=next((r['observation_sequence'] for r in rows if r['stage']==2),None)
    selected={first2,len(rows)-1};queries=[];comparisons=[];timings=[];rebuilds=[];hashes={};command_checks=[]
    for index,row in enumerate(rows):
        graph.update(row['slam']);stamp=row['observation_time_s'];pose=np.asarray(row['estimated_pose_se2'])
        if row['tracking']['tracked']:
            rgb_path=folder/'rgb'/f'{index:06d}.png';depth_path=folder/'depth_f32'/f'{index:06d}.npy'
            rgb=np.asarray(Image.open(rgb_path).convert('RGB'));depth=np.load(depth_path)
            hashes[str(rgb_path.relative_to(folder))]=sha(rgb_path);hashes[str(depth_path.relative_to(folder))]=sha(depth_path)
            frame=NativeFrame(rgb,depth,stamp,stamp,stamp,index);aligned=adapter.aligned_depth_grid(frame)
            began=time.perf_counter();stats=grid.integrate(aligned,pose);elapsed=time.perf_counter()-began
            timings.append(dict(sequence=index,wall_s=elapsed,rebuild=stats['correction_rebuild']))
            if stats['correction_rebuild']:rebuilds.append(timings[-1])
        checker.anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
        checker.startup_rotation=row['stage']==1
        if any(row['command_vw']):
            good=checker.certify_native_lease(pose,row['receiver_applied_vw'],row['command_vw'])
            command_checks.append(dict(sequence=index,stage=row['stage'],valid=bool(good),reason=checker.last_reason))
        frame_queries=[]
        if index in selected:
            checker.startup_rotation=False
            goals=[('forward_0p6m',pose+np.array([.6*np.cos(pose[2]),.6*np.sin(pose[2]),0.]))]
            measured=row.get('measured_goal_se2')
            if measured is not None:goals.append(('old_measured_docking_pose',np.asarray(measured)))
            task=row.get('task_navigation') or {};waypoint=task.get('planning_waypoint_se2')
            if waypoint is not None:goals.append(('old_planning_waypoint',np.asarray(waypoint)))
            for label,goal in goals:
                # Fresh planner: comparison uses only this exact causal map.
                route=RoutePlannerAdapter(config).route(checker,pose,goal)
                lease=None
                if route['commands']:lease=bool(checker.certify_native_lease(pose,row['receiver_applied_vw'],route['commands'][0]))
                item=dict(sequence=index,time_s=stamp,role=label,goal=goal.tolist(),route=route,
                    first_native_lease_and_all_brakes=lease,current_RGBD_localization_horizon_checked=False,
                    new_controller_executed=False)
                queries.append(item);frame_queries.append(item)
        if index in snapshots:
            with np.load(snapshots[index]) as old:
                free,hit=grid.layers();old_free=old['single_free'];old_hit=old['single_occupied']
                comparison=dict(sequence=index,time_s=stamp,old_free=int(old_free.sum()),new_free=int(free.sum()),
                    old_hit=int(old_hit.sum()),new_hit=int(hit.sum()),occupied_equal=bool(np.array_equal(hit,old_hit)),
                    added_free=int((free&~old_free).sum()),lost_free=int((old_free&~free).sum()))
                comparisons.append(comparison)
                np.savez_compressed(output/'maps'/snapshots[index].name,sequence=index,time_s=stamp,pose=pose,
                    origin=grid.origin,resolution=grid.resolution,old_free=old_free,old_occupied=old_hit,
                    **checker.export(),queries_json=np.array(json.dumps(frame_queries)))
        if index%50==0:print(json.dumps(dict(case=folder.name,sequence=index,free=int(grid.free_voxels().sum()),rebuilds=grid.rebuilds)),flush=True)
    regular=[t['wall_s'] for t in timings if not t['rebuild']]
    report=dict(revision=REVISION,case=folder.name,source_case=str(folder),source_decisions_sha256=sha(folder/'decisions.jsonl'),
        source_frames=len(rows),tracked_frames=len(timings),snapshots= len(comparisons),comparisons=comparisons,
        all_obstacles_identical=all(c['occupied_equal'] for c in comparisons),queries=queries,
        regular_map_ms=dict(p50=float(np.median(regular)*1000),p95=float(np.percentile(regular,95)*1000),maximum=float(max(regular)*1000)),
        rebuilds=rebuilds,raster=grid.raster_receipt,final_map=grid.stats,
        old_commands_replayed=len(command_checks),old_command_rejections=[c for c in command_checks if not c['valid']],
        new_native_runs=0,new_model_calls=0,GT_input=False,future_sources_used=False,full_volume_free_proof=False,
        source_hashes_file='input_sha256.json',scores_rewritten=False)
    write(output/'input_sha256.json',hashes);write(output/'timeline.json',timings);write(output/'command_replay.json',command_checks);write(output/'report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['queries','comparisons','final_map']}),flush=True)
    if not report['all_obstacles_identical'] or report['old_command_rejections']:raise SystemExit(1)

if __name__=='__main__':main()
