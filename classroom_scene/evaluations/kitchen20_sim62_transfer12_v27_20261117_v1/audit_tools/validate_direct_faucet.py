"""Audit actual direct faucet semantics and geometrical front sources; no GT."""
from collections import Counter
from pathlib import Path
import json
import math
import sys
import numpy as np

OUT=Path(__file__).resolve().parents[1]
CASE=OUT/'runs/kitchen20_12'
read=lambda p:json.loads(p.read_text())


def main():
    from workarea_provenance import WorkareaAudit
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    by_seq={r['observation_sequence']:r for r in rows}
    proof=WorkareaAudit(rows,CASE)
    from femto_dev.navigation import depth_surface_samples
    from rgbdnav.contracts import base_from_optical
    from rgbd_v4.edge_reference import fit_front_edges
    from rgbd_v4.target import base_points
    cfg=proof.config;nav=cfg['development']['stage2_navigation'];op=nav['operable']
    assert nav['revision']=='rgbd-v4-target-centered-dev-v27'
    assert nav['semantic_experiment']['target_prompts']['sink']==['faucet']
    assert 'sink_parts' not in nav['semantic_experiment']
    assert 'staged_approach' not in nav['depth_v2']
    records=[];issues=[];fronts=[];seen=set();commits=[];views={}
    for path in sorted((CASE/'inference').glob('*.receipt.json')):
        receipt=read(path)
        if receipt['category']!='sink':continue
        seq=receipt['sequence'];response=path.with_name(path.name.replace('.receipt.json','.response.npz'))
        with np.load(response) as data:
            evidence=json.loads(str(data['identity_evidence_json'].item()))
            checks=dict(ordinary_current_detection_field=len(data['masks'])==receipt['targets'],
                no_component_pair=all(e is None for e in evidence),
                no_separate_landmarks=len(data['identity_landmark_masks'])==receipt['identity_landmarks']==0,
                actual_faucet_prompt=receipt['semantic_experiment']['target_prompts']['sink']==['faucet'],
                no_sink_parts='sink_parts' not in receipt['semantic_experiment'])
        records.append(dict(sequence=seq,time_s=receipt['time_s'],targets=receipt['targets'],checks=checks))
        if not all(checks.values()):issues.append(dict(sequence=seq,kind='semantic_contract',checks=checks))
    for row in rows:
        if row['goal_category']!='sink':continue
        seq=row['observation_sequence'];track=row['v4']['target_track']
        assert 'faucet_anchor' not in track
        view=track.get('latest_view')
        if view is not None:views.setdefault(view['sequence'],view)
        assoc=track['association']
        if assoc.get('reason')=='stopped_complete_pair_committed':
            key=tuple(assoc['confirmation_sequences'])
            if not any(tuple(c['confirmation_sequences'])==key for c in commits):commits.append(assoc)
        edge=row['v4']['workarea_edge']
        if 'sequence' not in edge:continue
        source_seq=edge['sequence'];key=(row['leg'],source_seq)
        if key in seen:continue
        seen.add(key);source=by_seq[source_seq];pose=np.asarray(source['estimated_pose_se2'])
        checks=dict(causal=source_seq<=seq,same_leg=source['leg']==row['leg'],
            original_time=edge['time_s']==source['observation_time_s'],
            independent_of_basin_semantic_mask='surface_association' not in edge)
        frame=proof.frame(source_seq)
        depth=proof.adapter.project(frame)[0]
        points,_=depth_surface_samples(depth,cfg['camera'],base_from_optical(cfg['camera']),stride=1)
        c,s=math.cos(pose[2]),math.sin(pose[2])
        rotation=np.array([[c,-s],[s,c]])
        world_normal=np.asarray(edge['normal']);prior_normal=rotation.T@world_normal
        targets=[]
        for target in (source['v4']['target_track'].get('region_center'),
            source['v4'].get('live_target',{}).get('center_world'),
            (source.get('measured_target') or {}).get('center')):
            if target is not None and not any(np.array_equal(target,x) for x in targets):targets.append(np.asarray(target))
        matches=[]
        for target in targets:
            region=base_points(target[None,:],pose)[0]
            for model in fit_front_edges(points,region,[0.,0.],op,prior_normal):
                normal=rotation@model['normal'];point=rotation@model['point']+pose[:2]
                error=dict(normal=float(np.linalg.norm(normal-world_normal)),
                    plane_offset_m=float(abs((point-np.asarray(edge['point']))@world_normal)),
                    tangent_projection_m=float(abs((point-np.asarray(edge['point']))@np.asarray(edge['tangent']))),
                    span_m=float(abs(model['span_m']-edge['span_m'])),
                    residual_m=float(abs(model['residual_m']-edge['residual_m'])))
                if max(error.values())<1e-6:matches.append(dict(target_world=target.tolist(),error=error,points=model['points']))
        checks['recomputed_current_depth_front']=bool(matches)
        item=dict(sequence=source_seq,time_s=source['observation_time_s'],checks=checks,matches=matches,
            recorded_point=edge['point'],recorded_normal=edge['normal'],
            original_depth_sample_count=len(points),target_candidates=[x.tolist() for x in targets])
        fronts.append(item)
        if not all(checks.values()):issues.append(dict(sequence=source_seq,kind='front_geometry_source',checks=checks))
    complete=sum(v.get('complete_view',False) for v in views.values())
    metric=sum(v.get('complete_view',False) and v.get('metric_ready',False) for v in views.values())
    last=rows[-1];sink=[r for r in rows if r['goal_category']=='sink']
    findings=[f"本轮实际 sink 请求 {len(records)} 次，目标均通过普通 faucet 检测字段传入；独立 landmark 和盆体配对均为0。",
        f"洗手架停稳目标提交 {len(commits)} 个窗口；独立核对当前几何前缘来源 {len(fronts)} 份。",
        '水龙头负责定位与图像居中，附近当前深度负责前缘；本审计不赋予附近几何盆体身份保证。']
    result=dict(passed=not issues,scope='Actual current RGB requests, archived faucet detections, stopped target commits and raw-depth front fits. No GT or replacement actions.',
        issues=issues,semantic_requests=records,geometric_front_sources=fronts,stopped_target_commits=commits,
        sink_requests=len(records),sink_geometry_commits=len(commits),sink_geometric_front_sources=len(fronts),
        complete_views=complete,complete_metric_views=metric,
        sink_status_counts=dict(Counter(r['status'] for r in sink)),
        final_status=last['status'],final_time_s=last['observation_time_s'],
        final_target_source=None if not sink else sink[-1]['v4']['target_track']['source_sequence'],
        final_front=None if not sink else sink[-1]['v4']['workarea_edge'],findings_zh=findings,
        navigation_runs_from_audit=0,model_calls_from_audit=0,basin_or_frame_semantic_identity_guaranteed=False)
    (OUT/'direct_faucet_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['passed','issues','sink_requests','sink_geometry_commits','sink_geometric_front_sources','final_status']},ensure_ascii=False))
    assert result['passed']


if __name__=='__main__':main()
