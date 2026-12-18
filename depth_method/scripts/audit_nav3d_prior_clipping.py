"""Compare whole-cell and exact body-intersection prior proofs on an old stop."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=Path,required=True)
    parser.add_argument('--case',type=Path,required=True)
    parser.add_argument('--query-cache',type=Path,required=True)
    args = parser.parse_args()
    run,case = args.round.resolve(),args.case.resolve()
    sys.path[:0] = [str(run/'frozen_source/depth_method'),str(run/'frozen_source/our_method')]
    from femto_dev.stage2_body import LayeredBodyChecker,clip_rectangle
    from femto_dev.stage2_lattice import BodyLatticePlanner
    from rgbnav.motion_lease import leased_motion_safe
    with args.query_cache.open('rb') as source:
        grid = pickle.load(source)  # Our own previously verified diagnostic cache.
    settings = json.loads((run/'frozen_source/depth_method/config/femto_stage2_nav3d_v4.json').read_text())
    assert settings['evidence']==grid.config['development']['stage2_navigation']['evidence']
    grid.config['development']['stage2_navigation'] = settings
    decision = json.loads((case/'decisions.jsonl').read_text().splitlines()[-1])
    pose = np.asarray(decision['estimated_pose_se2'])
    anchor = np.asarray(decision['prior_anchor_se2'])
    query = np.asarray(decision['blocking_volume']['pose'])
    def hashes():
        return {k:hashlib.sha256(getattr(grid,k).tobytes()).hexdigest()
                for k in ['free_at','occupied','seen','source_budget','current_pose']}
    before = hashes()
    settings['exact_start_prior_intersections'] = False
    old = LayeredBodyChecker(grid)
    old.anchor = anchor.copy()
    old_report = old.diagnostic(old.assess(query))
    settings['exact_start_prior_intersections'] = True
    new = LayeredBodyChecker(grid)
    new.anchor = anchor.copy()
    new_report = new.diagnostic(new.assess(query))
    points = np.asarray(old_report['missing_xyz']).reshape(-1,3)
    c,s = np.cos(query[2]),np.sin(query[2])
    rotation = np.array([[c,-s],[s,c]])
    pieces = []
    for point in points:
        record = dict(cell_center=point.tolist(),
                      whole_cell_radius_bound_m=float(np.linalg.norm(point[:2]-anchor[:2])+np.sqrt(2)*grid.resolution/8),
                      body_intersections=[])
        for box in grid.config['robot']['collision_boxes_base']:
            center = np.asarray(box['center'])
            half = np.asarray(box['size'])/2+grid.config['robot']['obstacle_margin_m']
            low = max(point[2]-grid.z_resolution/4,center[2]-half[2])
            high = min(point[2]+grid.z_resolution/4,center[2]+half[2])
            if low>high+1e-12:
                continue
            square = point[:2]+np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*grid.resolution/8
            polygon = clip_rectangle((square-query[:2])@rotation,center[:2]-half[:2],center[:2]+half[:2])
            if len(polygon):
                vertices = polygon@rotation.T+query[:2]
                record['body_intersections'].append(dict(vertices_xy=vertices.tolist(),z_interval=[low,high],
                    maximum_start_radius_m=float(np.linalg.norm(vertices-anchor[:2],axis=1).max())))
        pieces.append(record)
    goal = pose.copy()
    goal[:2] += .9*np.array([np.cos(pose[2]),np.sin(pose[2])])
    route = BodyLatticePlanner(grid.config).route(new,pose,goal,require_yaw=False)
    first = np.asarray(route['commands'][0]) if route['commands'] else None
    leased = bool(first is not None and leased_motion_safe(new,pose,decision['receiver_applied_vw'],first))
    after = hashes()
    result = dict(scope='old_stop_exact_body_volume_prior_proof_not_new_navigation',
        passed=not old_report['valid'] and new_report['valid'] and before==after,
        original_prior_radius_m=grid.dev['cleared_start_radius_m'],
        original_prior_height_m=settings['start_prior_z_bounds_m'],body_margin_m=grid.config['robot']['obstacle_margin_m'],
        old_query=old_report,new_query=new_report,pieces=pieces,route=route,
        first_route_command_passes_all_early_brakes=leased,
        measured_map_arrays_unchanged=before==after,measured_map_sha256=before,
        GT_or_future_policy_inputs=False,new_native_executions=0,
        query_cache_is_diagnostic_only_not_a_native_initial_map=True)
    (run/'prior_clipping_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['pieces','measured_map_sha256','route']},ensure_ascii=False),flush=True)
    if not result['passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
