"""Post-hoc truth alignment and latency audit; never a controller input."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import numpy as np
from rgbnav.evaluation import yaw,wrap
from rgbnav.stage3_comparison_runtime import write


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def timing(values):
    return dict(frames=len(values),p50_ms=float(np.quantile(values,.5)*1000),
                p95_ms=float(np.quantile(values,.95)*1000),maximum_ms=float(max(values)*1000)) if values else None


def enrich(folder,report):
    data=json.loads((report/'comparison_data.json').read_text());evidence=[]
    latency={m:[] for m in ['original','servo','servo_mpc']};solvers=[]
    for i,row in enumerate(data['cases']):
        if not row['stage3_reached']:continue
        ep=folder/f'eval_{i}'
        state=pickle.loads((ep/'controller_stage3_checkpoint.pkl').read_bytes())['policy']
        nav=state['navigator'];actual=np.load(ep/'physical_stage3_checkpoint.npz')['state']
        theta=float(yaw(actual[5:9]))-nav._pose[2]
        R=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        front=nav.edge_alignment.locked
        center=actual[2:4]+R@(front['center_xy']-nav._pose[:2]);normal=R@front['normal_xy']
        normal/=np.linalg.norm(normal);tangent=np.array([-normal[1],normal[0]])
        target=np.array(row['target']['center_m'][:2]);axis_heading=float(np.arctan2(-normal[1],-normal[0]))
        truth_heading={'sink':0.,'microwave':np.pi,'stove':np.pi/2,'toaster':np.pi/2}[row['target']['name']]
        row['entry_geometry']=dict(axis_distance_to_object_center_cm=abs(float((target-center)@tangent))*100,
            facade_heading_error_deg=abs(float(wrap(axis_heading-truth_heading)))*180/np.pi,
            support_center_world_xy=center.tolist(),support_outward_normal_world_xy=normal.tolist(),
            original_goal_world_xy=(actual[2:4]+R@(nav.practical_goal[:2]-nav._pose[:2])).tolist(),
            original_selected_standoff_m=float(nav.docking_standoff),
            entry_estimated_standoff_m=float((nav._pose[:2]-front['center_xy'])@front['normal_xy']),
            truth_used_only_for_posthoc_alignment=True)
        for name in ['controller_stage3_checkpoint.pkl','physical_stage3_checkpoint.npz']:
            evidence.append(dict(path=str(ep/name),sha256=sha(ep/name)))
        starts=[];first_scans=[]
        for mode,trial in row['trials'].items():
            branch=ep/mode
            starts.append(np.load(branch/'trajectory.npz')['states'][0,2:19])
            first_scan=branch/'lidar/frame_000001.npz'
            if first_scan.exists():first_scans.append(np.load(first_scan)['ranges_m'])
            obs=[json.loads(x) for x in (branch/'observations.jsonl').read_text().splitlines()]
            active=[o['policy_prediction'] for o in obs if not o.get('shared_entry_packet')
                and (trial['decision_stop_time_s'] is None or o['time_s']<=trial['decision_stop_time_s'])]
            latency[mode].extend(p['latency_wall_s'] for p in active)
            solvers.extend(p['stage3_control']['solver']['solve_wall_s'] for p in active
                if p.get('stage3_control',{}).get('solver',{}).get('analytic_jacobian'))
            trial['old_strict_success']=bool(trial['old_strict_success'] and trial['settled'])
        row['fork_check']=dict(maximum_state_difference=float(max(np.max(abs(s-starts[0])) for s in starts)),
            first_fresh_scans_bit_identical=bool(len(first_scans)==3 and all(np.array_equal(first_scans[0],s,equal_nan=True) for s in first_scans)))
    for mode,values in latency.items():data['summary'][mode]['pooled_decision_latency']=timing(values)
    data['analytic_solver_latency']=timing(solvers)
    data['entry_geometry_scope']='Original locked C1/RGB line aligned to truth using the common entry pose only after execution; geometric object center, not validated functional center.'
    data['geometry_evidence']=evidence
    parent=data['protocol'].get('parent_comparison')
    if parent:
        parent=Path(parent);updates=used=deadlines=executions=0
        for index in range(len(data['cases'])):
            result=json.loads((parent/f'eval_{index}/result.json').read_text());executions+=len(result['trials'])
            source=parent/f'eval_{index}/servo_mpc/observations.jsonl'
            for o in map(json.loads,source.read_text().splitlines()):
                s=o['policy_prediction'].get('stage3_control',{}).get('solver',{})
                if 'solve_and_check_wall_s' not in s:continue
                updates+=1;used+=int(s['used']);deadlines+=int(s['deadline'])
        data['engineering_history']=dict(parent_terminal_branches=executions,parent_mpc_updates=updates,
            parent_mpc_adopted=used,parent_mpc_deadlines=deadlines,current_terminal_branches=sum(len(r['trials']) for r in data['cases']),
            unique_stage3_entries=sum(r['stage3_reached'] for r in data['cases']),
            full_stage12_runs_in_parent=len(data['cases']),new_full_stage12_runs=0,
            warning='Parent and current branches reuse the same development entries; never count them as independent new tasks.')
    write(report/'comparison_data.json',data);write(report/'entry_geometry_evidence.json',evidence)
    write(folder/'analysis.json',data)
    document=(report/'Stage3_Controller_Comparison.html').read_text()
    start=document.index('const payload=')+len('const payload=');end=document.index(',D=payload.data,MEDIA=payload.media;',start)
    payload=json.loads(document[start:end]);payload['data']=data
    document=document[:start]+json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')+document[end:]
    (report/'Stage3_Controller_Comparison.html').write_text(document)
    print(json.dumps(dict(solver_latency=data['analytic_solver_latency'],summary=data['summary']),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();enrich(a.folder.resolve(),a.report.resolve())
