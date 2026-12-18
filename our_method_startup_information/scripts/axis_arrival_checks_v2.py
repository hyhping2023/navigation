"""Supplemental independent replay including the declared full-SAM ray correction.

Original audit files remain unchanged. Bounds and freshness gates are unchanged.
"""
import math
from types import SimpleNamespace
import numpy as np
from rgbnav.laser_front import confirm_laser_front
from rgbnav.object_front import front_errors
from rgbnav.geometry import base_from_camera,camera_intrinsics


def check_axis_arrival(row, history, folder, config):
    state=row['controller_state'];target=row['target_state'];settings=config['front_alignment']
    if (not config.get('axis_docking',{}).get('enabled') or not target.get('confirmed')
            or state.get('arrival_geometry_source') not in ('verified_RGB_axis_current_C1_and_fresh_SAM','verified_semantic_axis_observed_C1_support_and_fresh_SAM')
            or state.get('goal_role')!='precision' or not state.get('docking_goal_refined')):
        return False,[]
    checks=[t for t,n in zip(state.get('station_detection_times_s',[]),state.get('station_detection_counts',[])) if n]
    by_time={r['time_s']:r for r in history if r['time_s']<=row['time_s']}
    records=[]
    for stamp in sorted(set(checks)):
        r=by_time.get(stamp)
        if r is None:return False,records
        s=r['controller_state'];visual=r['target_state']
        with np.load(folder/f"frame_{r['frame']:06d}.npz") as z:
            transform=z['map_from_base'];pose=np.r_[transform[:2,3],math.atan2(transform[1,0],transform[0,0])]
            geometry=SimpleNamespace(tracked=r['tracked'],map_from_base=transform,
                lidar_points=z['lidar_points'],lidar_time_s=float(z['lidar_time_s']),
                lidar_diagnostics=r['mapping_state'].get('laser_pose_matching',{}))
            anchor=visual.get('verified_front_anchor')
            if s.get('arrival_geometry_source')=='verified_semantic_axis_observed_C1_support_and_fresh_SAM':
                anchor=s.get('support_boundary_front')
                if (not anchor or anchor.get('source')!='observed_C1_support_edge_axis_intersection'
                        or not anchor.get('geometry_ready') or anchor.get('view_baseline_m',0.)<.06):return False,records
                center=np.asarray(visual.get('center_xyz',[]))
                if center.shape!=(3,) or np.linalg.norm(center[:2]-anchor['object_center_xy'])>.6:return False,records
            front=confirm_laser_front(anchor,geometry,config,stamp)
            if front is None:return False,records
            mask=np.asarray(z['mask'],bool)
            if visual.get('visual_horizontal_complete'):
                vv,uu=np.nonzero(mask)
                if (not len(uu) or uu.min()<=3 or uu.max()>=mask.shape[1]-4
                        or visual.get('visual_association')=='causal_visual_prompt_track'):
                    return False,records
                if visual.get('visual_last_seen_s')==stamp:
                    camera=transform@base_from_camera(config['camera']);K=camera_intrinsics(config['camera'])
                    ray=camera[:3,:3]@np.array([(uu.mean()-K[0,2])/K[0,0],(vv.mean()-K[1,2])/K[1,1],1.])
                    normal=np.asarray(front['normal_xy']);denominator=float(normal@ray[:2])
                    if abs(denominator)>.2:
                        parameter=float(normal@(front['center_xy']-camera[:2,3])/denominator)
                        center=camera[:2,3]+parameter*ray[:2]
                        if parameter>0. and np.linalg.norm(center-front['center_xy'])<=.12:
                            front['center_xy']=center
            error=front_errors(front,pose,state['selected_standoff_m'])
            fresh=(visual.get('visual_last_seen_s')==stamp and r.get('detection_ran')
                and mask.sum()>=config['perception']['min_mask_pixels']
                and np.max(np.abs(s.get('safety_previous_velocity_vw',[100,100])))<=.005
                and np.max(np.abs(r['command_vw']))<=1e-9)
            kind=visual.get('visual_association')
            if kind=='causal_visual_prompt_track':
                seed_time=visual.get('semantic_tracking_seed_time_s')
                seed=by_time.get(seed_time)
                fresh=bool(fresh and seed is not None and seed['target_state'].get('confirmed')
                    and 0<=stamp-seed_time<=config['axis_docking']['tracking_seed_memory_s']
                    and r.get('tracked_target_mask_count',0)>0)
            else:fresh=bool(fresh and r.get('semantic_detection_count',r['detection_count'])>0)
            geometry_valid=(abs(error['lateral_m'])<=settings['lateral_tolerance_m']+1e-8
                and abs(error['distance_error_m'])<=settings['distance_tolerance_m']+1e-8
                and error['standoff_m']>0.
                and abs(error['heading_error_rad'])<=settings['heading_tolerance_rad']
                and abs(error['center_bearing_error_rad'])<.07)
            records.append(dict(time_s=stamp,frame=r['frame'],fresh_image=fresh,
                measured_laser_geometry_valid=bool(geometry_valid),errors=error,
                visual_association=kind,seed_time_s=visual.get('semantic_tracking_seed_time_s'),
                laser_points=front['laser_plane_points'],laser_rmse_m=front['laser_plane_rmse_m']))
            if not fresh or not geometry_valid:return False,records
    return bool(len(records)>=2 and row['time_s']-max(checks)<.6),records
