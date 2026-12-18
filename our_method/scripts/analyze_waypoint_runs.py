"""Post-hoc station progress and rotation-space ablation; never policy inputs."""
import argparse,json
from pathlib import Path
import numpy as np
from rgbnav.evaluation import read_json,write_json
from rgbnav.curvature_map import CurvatureMap
from rgbnav.curvature_navigator import CurvatureNavigator
from rgbnav.waypoint_navigator import RotationPocket


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--evaluation',type=Path,required=True)
    args=parser.parse_args();out=args.evaluation.resolve();manifest=read_json(out/'manifest.json');records=[]
    for number,case in enumerate(manifest['cases'],1):
        folder=out/'episodes'/case['id']
        if not (folder/'complete.json').exists():continue
        diagnostic=out/'policy_outputs'/f"episode_{number:03d}_{case['task']['target']['name']}"
        rows=[json.loads(l) for l in (diagnostic/'predictions.jsonl').read_text().splitlines()]
        with np.load(folder/'trajectory.npz') as trace:states=trace['states']
        visited={};checks=[];accepted=[]
        for index,row in enumerate(rows):
            control=row['controller_state'];station=control.get('station_id')
            if control.get('station_phase') in ('settle','align','observe','reacquire') and station not in visited:
                t=row['time_s'];visited[station]={'time_s':t,'xy_m':[float(np.interp(t,states[:,1],states[:,axis])) for axis in (2,3)]}
            if index and rows[index-1]['controller_state'].get('station_phase')=='observe' and row.get('detection_ran'):
                checks.append(row['time_s'])
                if row['target_state'].get('last_seen_age_s')==0. and row.get('detection_count',0):accepted.append(row['time_s'])
        distinct=[]
        for visit in visited.values():
            if not any(np.linalg.norm(np.array(visit['xy_m'])-p)<.15 for p in distinct):distinct.append(np.array(visit['xy_m']))
        row=rows[-1];counts={};center=row['target_state'].get('fine_center_xyz') or row['target_state'].get('center_xyz')
        if center is not None:
            with np.load(diagnostic/f"frame_{row['frame']:06d}.npz") as values:
                grid=CurvatureMap(manifest['adapter_config'])
                for name in grid.FIELDS:setattr(grid,name,np.zeros(values['known'].shape,np.float32))
                grid.origin=values['origin'].copy();grid.seen=values['known'].astype(np.float32)
                grid.log_odds=values['occupancy_log_odds'].copy();grid.time=row['time_s']
                grid.uncertainty_m=float(values['pose_uncertainty_m'])
                grid.recent_evidence=values['recent_evidence'].copy();grid.evidence_time=values['evidence_time'].copy()
                T=values['map_from_base'];pose=np.array([*T[:2,3],np.arctan2(T[1,0],T[0,0])])
                center=np.asarray(center);pocket=RotationPocket(grid)
                candidates=CurvatureNavigator(manifest['adapter_config']).standing_goals(grid,pose,center)
                for radius in manifest['adapter_config']['navigation']['target_standoff_candidates_m']:
                    selected=[g for g in candidates if abs(np.linalg.norm(g[:2]-center[:2])-radius)<1e-5]
                    counts[str(radius)]={'single_heading_footprints':len(selected),'full_rotation_and_stopping_reserve':sum(pocket.clear(g[:2]) for g in selected)}
        records.append({'id':case['id'],'station_visits':len(visited),'physically_distinct_station_locations_15cm':len(distinct),
            'repeated_nearby_station_visits':len(visited)-len(distinct),'station_rechecks':len(checks),'accepted_station_rechecks':len(accepted),
            'station_first_arrivals':list(visited.values()),'final_map_candidate_counts_by_standoff_m':counts,
            'final_estimated_center_range_m':row['controller_state'].get('target_center_range_m'),
            'final_estimated_center_bearing_error_rad':row['controller_state'].get('target_center_bearing_error_rad')})
    result={'kind':'posthoc_station_progress_and_rotation_space_ablation','records':records,
        'truth_scope':'Measured wheel-driven physical XY is used only here to count distinct stop locations; never policy inputs',
        'ablation_scope':'Single-heading candidates and full-turn disks are checked only on the final RGB map; rejected alternatives were not executed and are not proven physically safe'}
    write_json(out/'waypoint_analysis.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
