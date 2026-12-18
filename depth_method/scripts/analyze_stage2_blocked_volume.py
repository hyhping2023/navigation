"""Final measured-map / qualified-depth diagnostic; no new navigation."""
from pathlib import Path
import argparse, ast, json, math, sys
import numpy as np


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    folder=a.case.resolve();root=Path(__file__).resolve().parents[2]
    sys.path[:0]=[str(folder/'source_snapshot/depth_method'),str(folder/'source_snapshot/our_method')]
    from femto_dev.three_stage import StaticVisibilityMap,BodySweep3D,inside_boxes
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from rgbdnav.planning import wrap,advance
    from rgbdnav.contracts import pose_matrix,base_from_optical
    config=json.loads((folder/'derived_config.json').read_text());g=StaticVisibilityMap(config);adapter=NativeAdapter(config)
    ds=[json.loads(s)for s in(folder/'decisions.jsonl').read_text().splitlines()]
    source=ast.parse((root/'depth_method/scripts/analyze_femto_stop06.py').read_text())
    function=next(x for x in source.body if isinstance(x,ast.FunctionDef)and x.name=='missing_shell')
    namespace=dict(np=np,math=math,inside_boxes=inside_boxes)
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<archived_diagnostic_geometry>','exec'),namespace)
    missing_shell=namespace['missing_shell']
    with np.load(folder/'final_voxel_map.npz')as m:
        for key in ['free_at','occupied','seen','source_budget','current_pose']:
            setattr(g,key,m[key].copy())
        g.pose_budget=float(m['pose_budget']);g.time=float(m['time_s']);anchor=m['prior_anchor'].copy()
    if not np.allclose(anchor[:2],0.):raise ValueError('This diagnostic requires the unchanged initial map anchor at the origin')
    budget=0.;last=None;selected=[]
    for i,d in enumerate(ds):
        if not d['tracking']['tracked']:continue
        pose=np.array(d['estimated_pose_se2'])
        if last is not None:budget+=np.linalg.norm(pose[:2]-last[:2])*.01+abs(wrap(pose[2]-last[2]))*.001
        last=pose
        if not selected or d['observation_time_s']-selected[-1][1]>=.29:
            selected.append((i,d['observation_time_s'],budget,pose))
    rgb=np.zeros((720,1280,3),np.uint8)
    for i,t,source_budget,pose in selected:
        if g.time-t>g.dev['static_memory_max_s']:continue
        z=np.load(folder/'depth_f32'/f'{i:06d}.npy')
        frame=adapter.aligned_depth_grid(NativeFrame(rgb,z,t,t,t,i))
        g.archive.append((t,source_budget,i,np.linalg.inv(pose_matrix(pose)@base_from_optical(config['camera'])),frame.depth_m))
    q=np.array(ds[-1]['estimated_pose_se2']);checker=BodySweep3D(g);checker.anchor=anchor;results=[]
    for command in [[.015,0],[0,.25],[0,-.25],[.05,.25],[.05,-.25]]:
        probes=[advance(q,command,t)for t in np.linspace(0,.4,9)]
        okay=checker.batch_poses(probes);failed=np.flatnonzero(~okay)
        item=dict(command_vw=command,short_sweep_certified=bool(okay.all()))
        if len(failed):
            index=int(failed[0]);item.update(first_failed_time_s=float(np.linspace(0,.4,9)[index]),missing=missing_shell(g,probes[index]))
        results.append(item)
    report=dict(scope='final_map_with_qualified_archived_live_float_depth; no_new_navigation',
        case=folder.name,time_s=g.time,qualified_archive_frames=len(g.archive),
        pose_budget_reconstruction_difference_m=abs(budget-g.pose_budget),
        actual_nonzero_commands_validated_separately=True,probes=results,
        privileged_pose_or_obstacles_used=False)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(case=folder.name,probes=[{k:v for k,v in x.items()if k!='missing'}|dict(
        fine_missing=x.get('missing',{}).get('fine_missing'),height=x.get('missing',{}).get('missing_height_range_m'))for x in results])))


if __name__=='__main__':main()
