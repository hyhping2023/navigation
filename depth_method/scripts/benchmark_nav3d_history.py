"""Controlled correction replay: eager raster rebuilding vs local raw proofs."""
import argparse,hashlib,json,shutil,sys,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True)
    p.add_argument('--sequence',type=int,required=True);p.add_argument('--mode',choices=['eager','local'],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[2];out=a.output.resolve();out.mkdir(exist_ok=False,parents=True)
    hashes={}
    for directory,pattern in [('femto_dev','*.py'),('rgbdnav','*.py'),('config','*.json'),('assets','femto_nominal_self_depth.*')]:
        for src in (root/'depth_method'/directory).glob(pattern):
            relative=src.relative_to(root/'depth_method');dest=out/'source_snapshot'/relative
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
            hashes[str(relative)]=hashlib.sha256(src.read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n');shutil.copy2(__file__,out/'analysis_source.py')
    sys.path[:0]=[str(out/'source_snapshot'),str(root/'our_method')]
    import numpy as np
    from PIL import Image
    from femto_dev.navigation import NativeFrame,NativeAdapter
    from femto_dev.stage2_slam import compose,inverse,relative
    from femto_dev.stage2_evidence import PersistentEvidenceMap,DepthSource
    from femto_dev.stage2_body import LayeredBodyChecker
    rows=[json.loads(s) for s in (a.case/'decisions.jsonl').read_text().splitlines()]
    current=rows[a.sequence];graph_data=current['slam']
    class Graph:
        correction_revision=graph_data['correction_revision']
        anchor_id=max(0,graph_data['keyframes']-1)
        def source_pose(self,anchor,pose):
            return compose(inverse(graph_data['map_from_odom']),compose(graph_data['keyframe_map_poses'][anchor],
                relative(graph_data['keyframe_odom_poses'][anchor],pose)))
    config=json.loads((a.case/'derived_config.json').read_text())
    evidence=config['development']['stage2_navigation']['evidence']
    evidence.update(local_history_queries=a.mode=='local',replay_projection_cache=True)
    (out/'mapper_config.json').write_text(json.dumps(config,indent=2)+'\n')
    adapter=NativeAdapter(config);grid=PersistentEvidenceMap(config,Graph());began=time.perf_counter();input_hashes={}
    def frame(index):
        rgb=a.case/'rgb'/f'{index:06d}.png';depth=a.case/'depth_f32'/f'{index:06d}.npy'
        input_hashes[str(rgb)]=hashlib.sha256(rgb.read_bytes()).hexdigest();input_hashes[str(depth)]=hashlib.sha256(depth.read_bytes()).hexdigest()
        stamp=rows[index]['observation_time_s']
        native=NativeFrame(np.asarray(Image.open(rgb).convert('RGB')),np.load(depth),stamp,stamp,stamp,index)
        return adapter.aligned_depth_grid(native)
    for index,row in enumerate(rows[:a.sequence]):
        aligned=frame(index);depth=aligned.depth_m;depth.setflags(write=False)
        grid.sources.append(DepthSource(row['observation_time_s'],index,max(0,row['slam']['keyframes']-1),
            np.asarray(row['estimated_pose_se2']),depth))
    prepared=time.perf_counter();print(json.dumps(dict(status='sources_ready',sources=len(grid.sources),wall_s=prepared-began)),flush=True)
    grid.applied_correction_revision=Graph.correction_revision-1
    aligned=frame(a.sequence);rebuild_started=time.perf_counter()
    grid.integrate(aligned,np.asarray(current['estimated_pose_se2']))
    rebuilt=time.perf_counter();checker=LayeredBodyChecker(grid);checker.anchor=np.asarray(current['prior_anchor_se2'])
    queries=[];pose=np.asarray(current['estimated_pose_se2'])
    for duration in [.4,1.5]:
        for command in [[.03,0.],[.06,0.],[.06,.3],[.06,-.3],[0.,.25],[0.,-.25]]:
            good,detail=checker.motion(pose,command,duration,details=True)
            queries.append(dict(command=command,duration_s=duration,valid=bool(good),
                reason=None if good else detail['reason']))
    report=dict(scope='controlled_frozen_measurement_correction_replay_not_new_navigation',mode=a.mode,
        case=a.case.name,sequence=a.sequence,available_graph_correction=Graph.correction_revision,
        retained_sources=len(grid.sources),rebuild_wall_s=rebuilt-rebuild_started,
        local_query_wall_s=time.perf_counter()-rebuilt,queries=queries,
        free_evidence_time_not_refreshed=bool(np.nanmax(grid.free_at)<=current['observation_time_s']),
        GT_input=False,future_measurements_used=False,new_native_executions=0,
        time_s=grid.time,nominal_pose_budget_m=float(grid.pose_budget),
        occupied_voxels=int(grid.occupied.sum()),local_coarse_queries=grid.lazy_coarse_queries,
        cleared_by_four_original_depth_proofs=grid.lazy_history_cleared)
    (out/'input_sha256.json').write_text(json.dumps(input_hashes,indent=2)+'\n')
    (out/'completion.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
