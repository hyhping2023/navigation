"""Recompute rejected staging candidates on exact recorded causal snapshots."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import sys
import numpy as np

OUT=Path(__file__).resolve().parents[1]
CASE=OUT/'runs/kitchen20_12'
sys.path[:0]=[str(CASE/'source_snapshot/depth_method'),str(CASE/'source_snapshot/our_method')]
from femto_dev.navigation import NativeAdapter
from rgbdnav.contracts import base_from_optical
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes,translation_cover
from rgbd_v4.endpoint_staging import centered_lateral,optical_point

def main():
    read=lambda p:json.loads(p.read_text())
    rows=list(map(json.loads,(CASE/'decisions.jsonl').open()))
    config=read(CASE/'derived_config.json');op=config['development']['stage2_navigation']['operable']
    v4=config['development']['stage2_navigation']['v4'];v3=config['development']['stage2_navigation']['v3']
    adapter=NativeAdapter(config);rgb_from_base=adapter.rgb_from_depth@np.linalg.inv(base_from_optical(config['camera']))
    front=max(b['center'][0]+b['size'][0]/2 for b in config['robot']['collision_boxes_base'])
    reserve=v3['transit_tracking_reserve_m']+translation_cover(config['execution']['control_hz'],v3['transit_speed_m_s'],v3['exploration_speed_m_s'])
    probes=[]
    for row in rows:
        if row['status']!='v4_no_reachable_facing_region' or row['goal_category']!='sink':continue
        seq=row['observation_sequence'];path=CASE/'maps'/f'{seq:06d}.npz'
        if not path.exists():continue
        with np.load(path) as data:
            assert abs(float(data['time_s'])-row['observation_time_s'])<1e-8
            circle=CircleMap(data['single_free'],data['single_occupied'],data['origin'],float(data['resolution']),
                float(data['v3_circle_radius_m']),prior=(data['prior_anchor'],.5))
            occupied=data['single_occupied'].copy();unknown=data['single_unknown'].copy()
        routes=ReservedRoutes(circle,reserve)
        edge=row['v4']['workarea_edge'];target=np.array(row['measured_target']['center'])
        n=np.array(edge['normal']);t=np.array(edge['tangent']);yaw=edge['yaw'];pose=np.array(row['estimated_pose_se2'])
        projected=target[:2]+((np.array(edge['point'])-target[:2])@n)*n
        goal0=projected+n*(front+v4['desired_gap_m'])
        ideal=centered_lateral(target,goal0,yaw,t,rgb_from_base)
        candidates=[]
        for gap in (.40,.45,.50):
            for offset in (0.,-.02,.02,-.04,.04):
                lateral=ideal+offset;end=goal0+t*lateral;point=end+n*(gap-v4['desired_gap_m'])
                optical=optical_point(target,end,yaw,rgb_from_base)
                uv=(adapter.kr@optical)[:2]/optical[2]-.5
                error=float(abs((uv[0]+.5)/config['development']['rgb']['width']-.5))
                inside=np.argwhere(circle.blocked)
                lower=circle.origin+inside*circle.resolution
                distance=np.linalg.norm(np.maximum(np.maximum(lower-point,point-(lower+circle.resolution)),0.),axis=1)
                blockers=inside[distance<=circle.radius+1e-12]
                cells=[dict(index=ij.tolist(),lower_xy=(circle.origin+ij*circle.resolution).tolist(),
                    occupied=bool(occupied[tuple(ij)]),unknown=bool(unknown[tuple(ij)])) for ij in blockers]
                clear=bool(routes.clear(point))
                reason=('lateral_limit' if abs(lateral)>.3 else 'image_center_window' if error>v4['horizontal_center_tolerance']
                    else 'staging_circle_blocked' if not clear else 'route_unavailable' if routes.plan(pose,point) is None else 'reachable')
                candidates.append(dict(gap_m=gap,lateral_m=float(lateral),point=point.tolist(),
                    final_body_origin=end.tolist(),predicted_final_center_error=error,
                    raw_circle_clear=bool(circle.clear(point)),reserved_circle_clear=clear,
                    blocking_cells_in_raw_circle=cells,rejection=reason))
        probes.append(dict(sequence=seq,time_s=row['observation_time_s'],current_circle_clear=bool(circle.clear(pose)),
            target=target.tolist(),edge=edge,ideal_lateral_m=float(ideal),candidates=candidates,
            rejection_counts=dict(Counter(c['rejection'] for c in candidates)),
            snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    states=np.load(CASE/'states_eval_only.npy');initial=states[np.argmin(abs(states[:,0]-rows[0]['observation_time_s']))]
    # One initial coordinate alignment, posthoc only. Map yaw is not world yaw.
    yaw_offset=rows[0]['estimated_pose_se2'][2]-float(initial[4])
    definition=read(CASE/'station_goal_definitions_eval_only.json')['definitions']['sink']
    normal=np.array(definition['normal']);world_front=math.atan2(-normal[1],-normal[0])
    diagnostics=[]
    for probe in probes:
        difference=math.remainder(probe['edge']['yaw']-(world_front+yaw_offset),2*math.pi)
        diagnostics.append(dict(sequence=probe['sequence'],map_front_yaw_deg=math.degrees(probe['edge']['yaw']),
            original_station_front_in_initial_map_deg=math.degrees(world_front+yaw_offset),
            front_yaw_error_deg=math.degrees(difference),GT_posthoc_only=True))
    passed=bool(probes) and all(not any(c['rejection']=='reachable' for c in p['candidates']) for p in probes)
    result=dict(passed=passed,scope='Exact recorded map snapshots at original staging refusals. Enumeration only, no new action or counterfactual trajectory.',
        probes=probes,posthoc_front_orientation=diagnostics,initial_map_minus_world_yaw_rad=yaw_offset,
        new_navigation_runs=0,model_calls=0,GT_used_for_policy=False,
        limitations=['The generic measured front can fit real depth while identifying the wrong work-area boundary.',
            'This analysis does not establish that a changed front would produce successful navigation.'])
    (OUT/'staging_failure_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=passed,probes=[dict(sequence=p['sequence'],rejections=p['rejection_counts']) for p in probes],posthoc_front_orientation=diagnostics)))
    assert passed

if __name__=='__main__':main()
