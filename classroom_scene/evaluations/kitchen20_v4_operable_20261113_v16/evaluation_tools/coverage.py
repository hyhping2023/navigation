"""Summarize only branches and timing recorded during this actual run."""
from pathlib import Path
from collections import Counter
import json
import numpy as np

OUT=Path(__file__).resolve().parents[1]
plan=json.loads((OUT/'experiment_plan.json').read_text())
items=[];all_rows=[]
for name in plan['cases']:
    folder=OUT/'runs'/name/'native'/name
    rows=[json.loads(l) for l in (folder/'decisions.jsonl').open()]
    all_rows.extend(rows);continued={};seeded=[];guard=[]
    for r in rows:
        v=r['v4'];stamp=r['observation_time_s']
        d=v.get('seeded_depth',{})
        if d.get('observation_time_s')==stamp and d.get('status')=='raw_sensor_seeded_multiscale_depth_consensus':
            seeded.append(dict(sequence=r['observation_sequence'],time_s=stamp,reason=r['tracking']['reason'],consensus_strides=d['consensus_strides']))
        h=v.get('translation_handover',{})
        if h.get('observation_sequence')==r['observation_sequence'] and h.get('status') not in ('not_requested','not_used'):
            guard.append(dict(sequence=r['observation_sequence'],time_s=stamp,ready=h.get('ready'),status=h.get('status')))
        if v['transit_role']=='bearing_observation' and r['slam'].get('correction_revision',0)==0:
            choice=v.get('bearing_selection',{}).get('selected');path=v.get('transit_path')
            if choice and path:
                source=int(choice['source_sequence'])
                delta=float(np.linalg.norm(np.asarray(path[-1])[:2]-np.asarray(rows[source]['estimated_pose_se2'])[:2]))
                if delta>.65+1e-6:
                    key=(source,tuple(path[-1]))
                    continued.setdefault(key,dict(first_sequence=r['observation_sequence'],time_s=stamp,
                        source_sequence=source,distance_from_source_m=delta,
                        path_start_xy=path[0],path_end_xy=path[-1]))
    items.append(dict(case=name,frames=len(rows),statuses=dict(Counter(r['status'] for r in rows)),
        next_goal_local_scan_frames=sum(r['status']=='v4_next_goal_local_scan' for r in rows),
        next_goal_scan_completions=[r['observation_time_s'] for r in rows if r['status']=='v4_next_goal_scan_complete'],
        lateral_view_observation_selections=[dict(time_s=r['observation_time_s'],view=r['v4'].get('view_correction')) for r in rows if r['status']=='v4_lateral_staging_observation_selected'],
        pre_entry_joint_heading_corrections=[dict(time_s=r['observation_time_s'],command=r['command_vw'],visual=r['v4'].get('visual_control')) for r in rows if r['status']=='v4_pre_entry_joint_heading'],
        bounded_complete_view_handovers=[dict(time_s=r['observation_time_s'],reference=r['v4'].get('completed_view_bridge')) for r in rows if r['status']=='v4_completed_view_depth_handover'],
        complete_view_bridge_active_frames=sum(bool(r['v4'].get('completed_view_bridge',{})) and r['v4']['completed_view_bridge'].get('active',False) for r in rows),
        pending_view_expansions=[dict(time_s=r['observation_time_s'],view=r['v4'].get('view_correction')) for r in rows if r['status']=='v4_widen_pending_view'],
        pending_view_goal_mismatches=[dict(time_s=r['observation_time_s'],
            observation_point=r['v4']['view_correction']['point'],
            staging_region=r['v4'].get('staging_region')) for r in rows
            if r['v4'].get('view_correction') is not None and
            (r['v4'].get('staging_region') is None or
             np.linalg.norm(np.asarray(r['v4']['view_correction']['point'])-
                r['v4']['staging_region']['center'])>1e-5)],
        complete_view_replans=[r['observation_time_s'] for r in rows if r['status']=='v4_reselect_staging_from_complete_view'],
        bearing_transit_frames=sum(r['v4']['transit_role']=='bearing_observation' for r in rows),
        continued_observation_prefixes=list(continued.values()),seeded_depth_acceptances=seeded,
        translation_handover_checks=guard,translation_handover_denials=sum(not h['ready'] for h in guard),
        ordinary_loop_suspended_frames=sum(r['slam'].get('normal_loop_queries_suspended',False) for r in rows),
        graph_correction_revisions=sorted({r['slam'].get('correction_revision',0) for r in rows}),
        tracking_loss_frames=sum(not r['tracking']['tracked'] for r in rows)))
(OUT/'actual_branch_coverage.json').write_text(json.dumps(dict(scope='actual_executed_branch_counts_not_component_predictions',cases=items,new_navigation_runs_added=0),ensure_ascii=False,indent=2)+'\n')
keys=sorted({k for r in all_rows for k in r.get('computation_timings_s',{})})
timings={}
for key in keys:
    a=np.array([r['computation_timings_s'].get(key,0.) for r in all_rows])
    timings[key]=dict(mean_s=float(a.mean()),p50_s=float(np.median(a)),p95_s=float(np.percentile(a,95)),maximum_s=float(a.max()))
(OUT/'computation_breakdown.json').write_text(json.dumps(dict(scope='actual_synchronous_computation_not_realtime_acceptance',timings=timings,real_time_accepted=False),ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(cases=len(items),seeded=sum(len(i['seeded_depth_acceptances']) for i in items),continued=sum(len(i['continued_observation_prefixes']) for i in items))))
