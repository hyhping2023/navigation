"""Supplemental independent arrival replay using original async source masks.

Old reports keep their original checker and outcome. This checker rejects
missing source evidence rather than regenerating masks or trusting reported
laser centers. Raw masks can update a captured center only through the same
bounded ray/plane intersection used online.
"""
import math
from types import SimpleNamespace
import numpy as np
from rgbnav.geometry import camera_intrinsics,base_from_camera
from rgbnav.laser_front import confirm_laser_front
from rgbnav.object_front import front_errors


def copied(front):
    return {key:np.asarray(value,float) if key in ('center_xy','normal_xy') else value
        for key,value in front.items()}


def replay_fronts(history,folder,config):
    cache={};by_time={r['time_s']:r for r in history};K=camera_intrinsics(config['camera'])
    def data(row):
        frame=row['frame']
        if frame not in cache:
            with np.load(folder/f'frame_{frame:06d}.npz') as source:
                cache[frame]={key:source[key].copy() for key in source.files
                    if key in ('map_from_base','lidar_points','lidar_time_s','source_visual_valid',
                        'source_visual_mask','source_visual_time_s','source_visual_camera')}
        return cache[frame]
    anchor=None;captured=False;normal_plan=None;fronts={};updates=[]
    for row in sorted(history,key=lambda r:r['time_s']):
        if 'frame' not in row or 'controller_state' not in row:continue
        state=row['controller_state'];visual=row['target_state'];stamp=row['time_s']
        capture=bool(state.get('semantic_goal_region_captured'))
        parking=bool(state.get('parking_goal'))
        initialize=(capture and not captured) or (not capture and parking
            and (anchor is None or state.get('plan_id')!=normal_plan))
        captured=capture
        if initialize:
            seed=state.get('support_boundary_front') or visual.get('verified_front_anchor')
            if seed is None or not seed.get('geometry_ready'):return None,updates
            anchor=copied(seed);normal_plan=state.get('plan_id')
            # Capture and normal reserved planning install their seed after
            # this frame's laser-confirmation call, not before it.
            continue
        if not capture and not parking:
            anchor=None;normal_plan=None
        if anchor is None:continue
        saved=data(row);base=saved['map_from_base']
        geometry=SimpleNamespace(tracked=row['tracked'],map_from_base=base,
            lidar_points=saved['lidar_points'],lidar_time_s=float(saved['lidar_time_s']),
            lidar_diagnostics=row.get('lidar_pose',row['mapping_state'].get('laser_pose_matching',{})))
        front=confirm_laser_front(anchor,geometry,config,stamp)
        if front is None:continue
        visual_time=visual.get('visual_last_seen_s',-1e6)
        latest=max(visual_time,stamp-visual.get('last_seen_age_s',1e6))
        if 0.<=stamp-latest<.6 and visual.get('visual_horizontal_complete'):
            if not bool(saved.get('source_visual_valid',False)):return None,updates
            source_time=float(saved['source_visual_time_s']);source_row=by_time.get(source_time)
            if source_time!=visual_time or source_row is None or not source_row.get('tracked'):
                return None,updates
            if not 0.<=stamp-source_time<.6:return None,updates
            source_camera=data(source_row)['map_from_base']@base_from_camera(config['camera'])
            if not np.allclose(source_camera,saved['source_visual_camera'],rtol=0.,atol=1e-8):
                return None,updates
            mask=np.asarray(saved['source_visual_mask'],bool)
            if mask.shape!=(config['camera']['height'],config['camera']['width']):return None,updates
            vv,uu=np.nonzero(mask)
            if (len(uu)<config['perception']['min_mask_pixels'] or uu.min()<=3 or uu.max()>=mask.shape[1]-4
                    or visual.get('visual_association')=='causal_visual_prompt_track'):
                return None,updates
            centroid=np.array([uu.mean(),vv.mean()])
            if not np.allclose(centroid,visual.get('segmentation_centroid_uv',[np.nan,np.nan]),rtol=0.,atol=1e-6):
                return None,updates
            ray=source_camera[:3,:3]@np.array([(centroid[0]-K[0,2])/K[0,0],
                (centroid[1]-K[1,2])/K[1,1],1.])
            normal=front['normal_xy'];camera=source_camera[:2,3];denominator=float(normal@ray[:2])
            if abs(denominator)>.2:
                parameter=float(normal@(front['center_xy']-camera)/denominator)
                center=camera+parameter*ray[:2]
                if parameter>0. and np.linalg.norm(center-front['center_xy'])<=.12:
                    front['center_xy']=center;anchor=copied(front)
                    updates.append(dict(time_s=stamp,source_time_s=source_time,
                        center_xy=center.tolist(),source='original_full_mask_ray_and_original_C1_returns'))
        fronts[stamp]=front
    return fronts,updates


def check_axis_arrival(row,history,folder,config):
    state=row['controller_state'];target=row['target_state'];settings=config['front_alignment']
    if (not config.get('axis_docking',{}).get('enabled') or not target.get('confirmed')
            or state.get('arrival_geometry_source') not in ('verified_RGB_axis_current_C1_and_fresh_SAM',
                'verified_semantic_axis_observed_C1_support_and_fresh_SAM')
            or state.get('goal_role')!='precision' or not state.get('docking_goal_refined')):
        return False,[]
    if state.get('arrival_geometry_source')=='verified_semantic_axis_observed_C1_support_and_fresh_SAM':
        seed=state.get('support_boundary_front');center=np.asarray(target.get('center_xyz',[]))
        if (not seed or seed.get('source')!='observed_C1_support_edge_axis_intersection'
                or not seed.get('geometry_ready') or seed.get('view_baseline_m',0.)<.06
                or center.shape!=(3,) or np.linalg.norm(center[:2]-seed['object_center_xy'])>.6):
            return False,[]
    history=[r for r in history if r['time_s']<=row['time_s']]
    fronts,updates=replay_fronts(history,folder,config)
    if fronts is None:return False,[]
    checks=[t for t,n in zip(state.get('station_detection_times_s',[]),state.get('station_detection_counts',[])) if n]
    by_time={r['time_s']:r for r in history};records=[]
    for stamp in sorted(set(checks)):
        r=by_time.get(stamp);front=fronts.get(stamp)
        if r is None or front is None:return False,records
        s=r['controller_state'];visual=r['target_state']
        with np.load(folder/f"frame_{r['frame']:06d}.npz") as z:
            base=z['map_from_base'];pose=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
            mask=np.asarray(z['mask'],bool)
            fresh=bool(visual.get('visual_last_seen_s')==stamp and r.get('detection_ran')
                and mask.sum()>=config['perception']['min_mask_pixels']
                and bool(z.get('source_visual_valid',False)) and float(z['source_visual_time_s'])==stamp
                and np.array_equal(mask,z['source_visual_mask'])
                and np.max(np.abs(s.get('safety_previous_velocity_vw',[100,100])))<=.005
                and np.max(np.abs(r['command_vw']))<=1e-9)
        kind=visual.get('visual_association')
        if kind=='causal_visual_prompt_track':
            seed_time=visual.get('semantic_tracking_seed_time_s');seed=by_time.get(seed_time)
            fresh=bool(fresh and seed is not None and seed['target_state'].get('confirmed')
                and 0.<=stamp-seed_time<=config['axis_docking']['tracking_seed_memory_s']
                and r.get('tracked_target_mask_count',0)>0)
        else:fresh=bool(fresh and r.get('semantic_detection_count',r.get('detection_count',0))>0)
        error=front_errors(front,pose,state['selected_standoff_m'])
        valid=bool(abs(error['lateral_m'])<=settings['lateral_tolerance_m']+1e-8
            and abs(error['distance_error_m'])<=settings['distance_tolerance_m']+1e-8 and error['standoff_m']>0.
            and abs(error['heading_error_rad'])<=settings['heading_tolerance_rad']
            and abs(error['center_bearing_error_rad'])<.07)
        records.append(dict(time_s=stamp,frame=r['frame'],fresh_image=fresh,
            measured_laser_geometry_valid=valid,errors=error,visual_association=kind,
            original_mask_center_updates=sum(u['time_s']<=stamp for u in updates)))
        if not fresh or not valid:return False,records
    return bool(len(records)>=2 and row['time_s']-max(checks)<.6),records
