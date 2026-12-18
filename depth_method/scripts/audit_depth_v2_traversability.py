"""Causal, source-backed flat-floor rejection audit. No actuator interface."""
import argparse
from copy import deepcopy
import hashlib
import html
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'depth_method'),str(ROOT/'our_method')]
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.navigation import NativeAdapter,NativeFrame
from femto_dev.stage2_slam import compose,inverse,relative
from rgbdnav.contracts import project_depth,transform
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.required_volume import required_parts,occupied_status
from rgbd_v2.rejection_audit import part_record
from rgbd_v2.validation import freeze_sources,protected_assets
from rgbd_v2.diagnostics import export_layers,export_traversability


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


class RecordedGraph:
    correction_revision=0;anchor_id=0
    def update(self,data):
        self.correction_revision=data['correction_revision']
        self.maps=np.asarray(data['keyframe_map_poses']);self.odoms=np.asarray(data['keyframe_odom_poses'])
        self.map_from_odom=np.asarray(data['map_from_odom']);self.anchor_id=max(0,len(self.maps)-1)
    def source_pose(self,anchor,pose):
        return compose(inverse(self.map_from_odom),compose(self.maps[anchor],relative(self.odoms[anchor],pose)))


def trace_cell(grid,index,envelope):
    """Representative original pixels from the first/last contributing frames.

    The accumulated envelope, not these samples, owns collision authority.
    Retention gaps are reported explicitly and never shrink that envelope.
    """
    if envelope is None:return dict(available=False,reason='no_retained_envelope')
    wanted={envelope['first_sequence'],envelope['last_sequence']};found=[]
    low=np.r_[grid.origin+index[:2]*grid.resolution,grid.p['z_min_m']+index[2]*grid.z_resolution]
    high=low+[grid.resolution,grid.resolution,grid.z_resolution]
    for timestamp,budget,sequence,camera_from_map,depth in grid.archive:
        if sequence not in wanted:continue
        valid=np.isfinite(depth)&(depth>=grid.camera['depth_min_m'])&(depth<=min(grid.camera['depth_max_m'],grid.p['integration_max_depth_m']))
        v,u=np.nonzero(valid);points=project_depth(depth,grid.camera,stride=1)
        keep=points[:,2]<=grid.p['integration_max_depth_m'];points=points[keep]
        # project_depth uses the same row-major valid-pixel order.
        matrix=np.linalg.inv(camera_from_map);z=points[:,2]
        error=grid.p['depth_error_constant_m']+grid.p['depth_error_quadratic_m']*z*z
        world=transform(points,matrix);uncertainty=np.abs((points*(error/z)[:,None])@matrix[:3,:3].T)
        selected=np.flatnonzero(((world+uncertainty>=low)&(world-uncertainty<=high)).all(1))
        samples=selected[np.linspace(0,len(selected)-1,min(4,len(selected)),dtype=int)] if len(selected) else []
        found.append(dict(sequence=int(sequence),time_s=float(timestamp),pose_budget_m=float(budget),
            measured_contributing_pixels=int(len(selected)),representative_pixels_uv=[[int(u[i]),int(v[i])] for i in samples],
            representative_world_xyz_m=world[samples].tolist() if len(samples) else [],
            uncertainty_z_bounds_m=None if not len(selected) else
                [float((world[selected]-uncertainty[selected])[:,2].min()),float((world[selected]+uncertainty[selected])[:,2].max())]))
    return dict(available=bool(found),requested_source_sequences=sorted(wanted),sources=found,
                representative_samples_only=True,envelope_is_not_shrunk_by_trace=True)


def create_report(output,result,cell_audit,grid,checker):
    pose=np.asarray(result['query_pose_se2']);scale=380.;ox=250.;oy=240.
    xy=lambda p:(ox+(p[0]-pose[0])*scale,oy-(p[1]-pose[1])*scale)
    shapes=[]
    for row in grid.observed_ground.export(grid.time,grid.dev['static_memory_max_s']):
        point=grid.origin+(row[:2]+.5)*grid.resolution
        if np.linalg.norm(point-pose[:2])>.65:continue
        x,y=xy(point);shapes.append(f'<rect x="{x-8:.2f}" y="{y-8:.2f}" width="16" height="16" fill="#a98b67" opacity=".2"/>')
    c,s=np.cos(pose[2]),np.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
    for box in checker.boxes:
        center=np.asarray(box['center']);half=np.asarray(box['size'][:2])/2+checker.body.margin
        corners=(center[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half)@rot.T+pose[:2]
        coords=' '.join(f'{a:.2f},{b:.2f}' for a,b in map(xy,corners))
        shapes.append(f'<polygon points="{coords}" fill="none" stroke="#4668ad" stroke-width="2"/>')
    rows=[];colors={'COARSE_OVERLAP_ONLY':'#d18c00','UNCERTAINTY_OVERLAP':'#c84343','OCCUPIED_DETAILS_UNAVAILABLE':'#67616e','NO_REQUIRED_INTERSECTION':'#999'}
    for n,item in enumerate(cell_audit):
        point=np.array(item['cell_center_xyz_m']);a,b=xy(point);state=item['state'];color=colors.get(state,'#777')
        shapes.append(f'<a href="#cell{n}"><circle cx="{a:.2f}" cy="{b:.2f}" r="4" fill="{color}"><title>{html.escape(state)} z={point[2]:.3f}</title></circle></a>')
        env=item['envelope'];bounds='缺失' if env is None else f"{env['low'][2]:.4f}–{env['high'][2]:.4f}"
        rows.append(f'<tr id="cell{n}"><td>{n}</td><td>{html.escape(state)}</td><td>{bounds}</td><td><pre>{html.escape(json.dumps(item["source_trace"],ensure_ascii=False))}</pre></td></tr>')
    valid=result['candidate_query']['valid'];color='#16834a' if valid else '#c84343'
    a,b=xy(pose[:2]);shapes.append(f'<circle cx="{a}" cy="{b}" r="7" fill="{color}"/>')
    summary=html.escape(json.dumps({k:v for k,v in result.items() if k not in ('candidate_query','legacy_same_map_query','inputs_sha256')},ensure_ascii=False,indent=2))
    blocker=html.escape(json.dumps(result['candidate_query'].get('first_blocker'),ensure_ascii=False,indent=2))
    document=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Depth v2 平地通行因果审计</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:24px auto;padding:0 18px;color:#243247}}svg{{width:100%;max-width:500px;border:1px solid #ddd}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}.scroll{{overflow:auto}}.fig{{display:flex;flex-wrap:wrap;gap:20px}}.fig>div{{flex:1;min-width:260px}}</style>
<h1>Depth v2 平地通行因果审计</h1><p>旧RGB-D与当时在线位姿重放；新原生导航0次。本图只解释查询，不授权运动。</p>
<div class="fig"><div><svg viewBox="0 0 500 480">{''.join(shapes)}</svg><p>蓝线：含4 cm余量的车体。棕色：已观测地面附近返回。橙点：仅粗格交叠。红点：误差包络交叠。中心点颜色只表示当前位姿查询结果。</p></div>
<div><h2>第一个阻塞体积</h2><pre>{blocker}</pre><p>地面观测不等于整车通行。其余位姿尚未计算，未涂成绿色或障碍。</p></div></div>
<h2>结果与计数</h2><pre>{summary}</pre><p><a href="audit.json">完整审计JSON</a> · <a href="occupied_cells.json">逐格来源</a> · <a href="layers.npz">分层与局部诊断数据</a></p>
<h2>粗占据标签与来源</h2><div class="scroll"><table><tr><th>编号</th><th>精查状态</th><th>包络z范围 / m</th><th>原始来源像素</th></tr>{''.join(rows)}</table></div></html>'''
    (output/'index.html').write_text(document)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--end-sequence',type=int,default=181)
    parser.add_argument('--config',type=Path,default=ROOT/'depth_method/config/femto_depth_v2_traversability_v1.json')
    parser.add_argument('--audit-query-budget-s',type=float,default=30.)
    parser.add_argument('--reference-query',type=Path)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    frozen=freeze_sources(output)
    own=Path(__file__).resolve();target=output/'source_snapshot'/own.relative_to(ROOT)
    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(own.read_bytes())
    frozen[str(own.relative_to(ROOT))]=hashlib.sha256(own.read_bytes()).hexdigest()
    write(output/'source_sha256.json',frozen)
    write(output/'protected_before.json',protected_assets())
    folder=args.case.resolve();config=json.loads((folder/'derived_config.json').read_text())
    original=deepcopy(config);candidate=load_nav3d(args.config)
    config['development']['stage2_navigation']['depth_v2']=deepcopy(candidate['development']['stage2_navigation']['depth_v2'])
    config['mapping']['z_min_m']=0.;config['mapping']['obstacle_pixel_stride']=1
    config['development']['stage2_navigation']['evidence'].update(local_history_queries=True,query_local_current_frame_free=True)
    write(output/'actual_replay_config.json',config)
    write(output/'policy_candidate_config.json',candidate)
    rows=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    if not 0<=args.end_sequence<len(rows):raise ValueError('Query outside source timeline')
    graph=RecordedGraph();grid=DepthV2EvidenceMap(config,graph);adapter=NativeAdapter(config)
    inputs={name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('decisions.jsonl','derived_config.json')}
    began=perf_counter();valid_frames=0
    for i,row in enumerate(rows[:args.end_sequence+1]):
        graph.update(row['slam'])
        if not row['tracking']['tracked']:continue
        zpath=folder/'depth_f32'/f'{i:06d}.npy';rgbpath=folder/'rgb'/f'{i:06d}.png'
        for path in (zpath,rgbpath):inputs[str(path.relative_to(folder))]=hashlib.sha256(path.read_bytes()).hexdigest()
        raw=NativeFrame(np.asarray(Image.open(rgbpath).convert('RGB')),np.load(zpath),
                       row['observation_time_s'],row['observation_time_s'],row['observation_time_s'],i)
        pose=np.asarray(row['estimated_pose_se2']);grid.integrate(adapter.aligned_depth_grid(raw),pose);valid_frames+=1
        if i%30==0:print(json.dumps(dict(source_frame=i,wall_s=perf_counter()-began)),flush=True)
    row=rows[args.end_sequence]
    print(json.dumps(dict(phase='map_rebuilt',wall_s=perf_counter()-began)),flush=True)
    if not row['tracking']['tracked']:raise ValueError('Final source frame must track')
    if not np.isclose(grid.pose_budget,row['map']['pose_budget_m'],atol=1e-8):raise AssertionError('Pose-budget replay mismatch')
    settings=config['development']['stage2_navigation']['depth_v2']
    baseline=DepthV2Checker(grid,dict(backend_mode='full',require_full_padded_height=True,heading_bins=64))
    checker=DepthV2Checker(grid,settings)
    anchor=None if row['prior_anchor_se2'] is None else np.asarray(row['prior_anchor_se2'])
    baseline.anchor=anchor;checker.anchor=anchor
    old=baseline.assess(pose)
    print(json.dumps(dict(phase='legacy_query_complete',wall_s=perf_counter()-began)),flush=True)
    runtime_query=checker.assess(pose)
    print(json.dumps(dict(phase='runtime_query_complete',wall_s=perf_counter()-began)),flush=True)
    # Extra offline analysis time is explicitly separated from runtime config.
    checker.required.reports.clear();checker.traversability['soft_query_budget_s']=args.audit_query_budget_s
    checker.traversability['maximum_audit_records']=4096
    exact=checker.assess(pose)
    print(json.dumps(dict(phase='offline_query_complete',wall_s=perf_counter()-began)),flush=True)
    # Examine exactly the coarse labels returned by the unchanged checker on
    # this map. Required-volume pieces may exclude contact-only outside cells.
    reference_points=old['occupied_xyz']
    if args.reference_query is not None:
        reference=json.loads(args.reference_query.read_text())
        if reference['end_sequence']!=args.end_sequence or Path(reference['source_case']).resolve()!=folder:
            raise ValueError('Reference query must use exactly the same causal source case and end frame')
        reference_points=reference['body_query']['occupied_xyz']
        if len(reference_points)!=reference['body_query']['occupied_xyz_count']:
            raise ValueError('Reference occupied coordinates were truncated; cannot classify all labels')
        inputs['reference_query:'+str(args.reference_query.resolve())]=hashlib.sha256(args.reference_query.read_bytes()).hexdigest()
    cells=np.array([[*grid.cells(p[:2]),int(np.floor((p[2]-grid.p['z_min_m'])/grid.z_resolution))]
                    for p in reference_points],int).reshape(-1,3)
    cell_audit=[]
    for cell_number,cell in enumerate(cells):
        flat=int(np.ravel_multi_index(tuple(cell),grid.occupied.shape));env=grid.occupied_envelopes.get(flat)
        parts=list(required_parts(grid,checker.boxes,pose,[cell]));states=[occupied_status(grid,p)[0] for p in parts]
        state=('UNCERTAINTY_OVERLAP' if 'UNCERTAINTY_OVERLAP' in states else
               'OCCUPIED_DETAILS_UNAVAILABLE' if 'OCCUPIED_DETAILS_UNAVAILABLE' in states else
               'COARSE_OVERLAP_ONLY' if 'COARSE_OVERLAP_ONLY' in states else
               'NO_RETURN_ENVELOPE_IN_CELL' if states else 'NO_REQUIRED_INTERSECTION')
        cell_audit.append(dict(cell_index=cell.tolist(),cell_center_xyz_m=[*grid.xy(cell[:2]),grid.z[cell[2]]],
            state=state,envelope=None if env is None else {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in env.items()},
            parts=[part_record(grid,p,s,env) for p,s in zip(parts,states)],source_trace=trace_cell(grid,cell,env)))
        if cell_number%25==0:print(json.dumps(dict(phase='source_trace',cell=cell_number,wall_s=perf_counter()-began)),flush=True)
    counts={state:sum(r['state']==state for r in cell_audit) for state in sorted({r['state'] for r in cell_audit})}
    checker.sync();np.savez_compressed(output/'layers.npz',**export_layers(checker.layers),**export_traversability(checker))
    protected=protected_assets();write(output/'protected_after.json',protected)
    result=dict(scope='causal_original_depth_rejection_audit_not_native_navigation',source_case=str(folder),
        source_frames=valid_frames,end_sequence=args.end_sequence,query_pose_se2=pose.tolist(),
        original_prior_z_m=original['development']['stage2_navigation']['start_prior_z_bounds_m'],
        unchanged_margin_m=config['robot']['obstacle_margin_m'],new_native_runs=0,
        runtime_query=checker.diagnostic(runtime_query),candidate_query=checker.diagnostic(exact),
        legacy_same_map_query=baseline.diagnostic(old),coarse_occupied_cell_count=len(cells),occupied_cell_classification=counts,
        reference_query=None if args.reference_query is None else str(args.reference_query.resolve()),
        audit_query_budget_s=args.audit_query_budget_s,audit_budget_is_runtime_setting=False,
        envelope_storage_bytes=grid.occupied_envelopes.nbytes,observed_ground=grid.observed_ground.latest,
        input_hashes=inputs,protected_assets=protected,future_or_GT_policy_input=False,
        elapsed_wall_s=perf_counter()-began,navigation_accepted=False)
    write(output/'occupied_cells.json',cell_audit);write(output/'audit.json',result)
    create_report(output,result,cell_audit,grid,checker)
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_hashes','runtime_query','candidate_query','legacy_same_map_query')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
