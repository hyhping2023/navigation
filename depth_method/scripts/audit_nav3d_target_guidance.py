"""Audit target association and entry/docking guidance from completed logs."""
import argparse,hashlib,json,shutil,time
from pathlib import Path
import numpy as np

def read(path):return json.loads(path.read_text())
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',type=Path,required=True)
    folder=parser.parse_args().round.resolve();output=folder/'target_guidance_dataflow.json'
    if output.exists():raise FileExistsError(output)
    experiment=read(folder/'experiment.json')
    for name in experiment['cases']:
        while not (folder/'native'/name/'result.json').exists():time.sleep(5)
    errors=[];records=[]
    for name in experiment['cases']:
        case=folder/'native'/name;config=read(case/'derived_config.json')
        lifetime=config['development']['stage2_navigation']['docking']['target_memory_s']
        entry_required=config['development']['stage2_navigation'].get('target_approach_corridor',{}).get('enabled',False)
        decisions=[json.loads(line) for line in (case/'decisions.jsonl').read_text().splitlines()]
        handovers=0;rejections=0;identity_comparisons=0;entry_routes=0;docking_routes=0;previous=None
        for index,d in enumerate(decisions):
            diagnostic=d['stage2_approach_corridor']
            if diagnostic is not None and diagnostic['motion_authority']:
                errors.append([name,index,'entry_geometry_claims_motion_authority'])
            identity=d['stage2_target_identity'];rejections=max(rejections,identity['rejected_candidates'])
            rejection=identity['last_rejection']
            if rejection is not None and (rejection['sequence']>index or rejection['time_s']>d['observation_time_s']+1e-8):
                errors.append([name,index,'future_identity_rejection_source'])
            if d['status']=='nav3d_certified_alignment_handover':
                handovers+=1
                if entry_required and (diagnostic is None or not diagnostic['prepared']):
                    errors.append([name,index,'handover_without_entry_alignment'])
                action=d['action_goal_assessment'];assessment=d['docking_candidate_assessment'];route=d['stage2_route']
                if (assessment['status']!='certified_endpoint' or not action['route_certified'] or
                        not route['complete'] or route['map_revision']!=d['map']['revision'] or
                        not np.allclose(action['planning_goal_se2'],assessment['goal_se2'],atol=1e-6,rtol=0)):
                    errors.append([name,index,'handover_without_matching_docking_connector'])
        for path in sorted((case/'maps').glob('*.npz')):
            with np.load(path,allow_pickle=False) as saved:
                index=int(saved['sequence']);d=decisions[index];current=dict(sequence=index,
                    center=saved['target_center'].copy(),normal=saved['target_normal'].copy(),
                    time_s=float(saved['target_time_s']),complete=d['target_identity_anchor'],
                    correction_revision=d['slam']['correction_revision'])
                if (previous is not None and previous['complete'] and len(previous['center']) and len(current['center']) and
                        0<=d['observation_time_s']-previous['time_s']<lifetime and
                        previous['correction_revision']==current['correction_revision']):
                    identity_comparisons+=1
                    if (np.linalg.norm(current['center'][:2]-previous['center'][:2])>.3+1e-6 or
                            current['normal']@previous['normal']<np.cos(np.deg2rad(25))-1e-7):
                        errors.append([name,index,'unassociated_geometry_replaced_live_identity'])
                previous=current
                if saved['goal_route_certified']:
                    docking_routes+=1;assessment=json.loads(str(saved['goal_assessment_json']))
                    if (not saved['planning_goal_route_certified'] or not saved['goal_endpoint_certified'] or
                            not np.allclose(saved['planning_goal_se2'],assessment['goal_se2'],atol=1e-6,rtol=0)):
                        errors.append([name,index,'entry_route_mislabeled_as_docking_route'])
                if d['action_goal_assessment'].get('planning_goal_role')=='target_corridor_entry' and saved['planning_goal_route_certified']:
                    entry_routes+=1
        records.append(dict(case=name,frames=len(decisions),stage3_handovers=handovers,
            identity_rejected_candidates=rejections,identity_snapshot_comparisons=identity_comparisons,
            certified_docking_route_snapshots=docking_routes,certified_entry_route_snapshots=entry_routes))
    snapshot=folder/'final_analysis_source';snapshot.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__),snapshot/Path(__file__).name)
    result=dict(scope='target_association_and_entry_guidance_dataflow_not_navigation_acceptance',passed=not errors,
        errors=errors,cases=records,new_native_executions=0,
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
