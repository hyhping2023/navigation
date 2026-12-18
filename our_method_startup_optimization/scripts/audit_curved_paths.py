"""Reproduce hybrid arc edges and active command prefixes on exact online maps."""
import argparse,json,math
from pathlib import Path
import numpy as np
from rgbnav.curvature_map import CurvatureMap,ArcChecker
from rgbnav.evaluation import read_json,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--evaluation",type=Path,required=True)
    parser.add_argument("--diagnostics",default="policy_outputs")
    parser.add_argument("--output-name",default="curved_path_audit.json")
    args=parser.parse_args();out=args.evaluation.resolve();manifest=read_json(out/"manifest.json");records=[]
    for number,case in enumerate(manifest["cases"],1):
        folder=out/args.diagnostics/f"episode_{number:03d}_{case['task']['target']['name']}"
        if not (folder/"predictions.jsonl").exists():continue
        plans=set();edges=curved=prefixes=arrivals=pockets=turn_stations=0;violations=[];axis_source_checks=[]
        startup_anchor=None;startup_routes=0
        history=[json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
        from replay_ray_refinement import RayReplay
        ray_replay=RayReplay(folder,history,manifest['adapter_config'])
        for line in (folder/"predictions.jsonl").read_text().splitlines():
            row=json.loads(line);state=row["controller_state"];plan_id=state.get("plan_id",0)
            waypoint=manifest['adapter_config'].get('waypoints',{}).get('enabled',False)
            if (manifest['adapter_config'].get('method_revision') in ('v5.1','v5.2','v5.3','v5.4') or manifest['adapter_config'].get('front_alignment',{}).get('enabled')) and row['reason']=='visual_approach_complete':
                arrivals+=1;p=manifest['adapter_config'];radius=state.get('target_center_range_m')
                valid=(state.get('goal_role')=='precision' and state.get('docking_goal_refined') and
                    radius is not None and min(p['navigation']['target_standoff_candidates_m'])-.06<=radius<=p['navigation']['preferred_standoff_m']+.10 and
                    abs(state.get('target_center_bearing_error_rad',100))<.07 and
                    state.get('segmentation_source_age_s',100)<p['landmarks']['freshness_s'])
                if p.get('front_alignment',{}).get('enabled'):
                    f=p['front_alignment'];error=state.get('front_errors',{});front=row.get('target_state',{}).get('front_pose') or {}
                    observed=front.get('observation_times_s',[])
                    accepted=[t for t,n in zip(state.get('station_detection_times_s',[]),state.get('station_detection_counts',[]))
                        if n and any(abs(t-stamp)<1e-8 for stamp in observed)]
                    valid=(state.get('goal_role')=='precision' and state.get('docking_goal_refined')
                        and state.get('front_pose_ready') and front.get('ready')
                        and abs(error.get('lateral_m',100))<=f['lateral_tolerance_m']+1e-8
                        and abs(error.get('distance_error_m',100))<=f['distance_tolerance_m']+1e-8
                        and error.get('standoff_m',-1)>0.
                        and abs(error.get('heading_error_rad',100))<=f['heading_tolerance_rad']
                        and abs(error.get('center_bearing_error_rad',100))<.07
                        and row['time_s']-front.get('last_seen_s',-100)<.6
                        and len(set(accepted))>=2)
                if state.get('arrival_geometry_source') in ('verified_RGB_axis_current_C1_and_fresh_SAM','verified_semantic_axis_observed_C1_support_and_fresh_SAM'):
                    from axis_arrival_checks import check_axis_arrival
                    valid,_=check_axis_arrival(row,history,folder,p)
                    if p.get('late_station_approach',{}).get('enabled'):
                        from axis_arrival_checks_ledger import check_axis_arrival as check_original_sources
                        legacy_valid=valid
                        valid,source_records=check_original_sources(row,history,folder,p)
                        axis_source_checks.append(dict(frame=row['frame'],legacy_checker_passed=bool(legacy_valid),
                            original_mask_source_checker_passed=bool(valid),source_records=source_records))
                if state.get('arrival_geometry_source')=='verified_metric_RGB_facade_and_fresh_SAM':
                    from metric_arrival_checks import check_metric_arrival
                    valid,metric_records=check_metric_arrival(row,history,folder,p)
                    if not valid:violations.append({'frame':row['frame'],'reason':'metric_arrival_evidence_replay_failed','records':metric_records})
                if p.get('visual_tracking_extent',{}).get('enabled'):
                    from tracking_extent_checks import check_tracking_extent
                    tracking_valid,tracking_records=check_tracking_extent(row,history,folder,p)
                    valid=valid and tracking_valid
                    if not tracking_valid:violations.append({'frame':row['frame'],'reason':'tracking_extent_evidence_replay_failed','records':tracking_records})
                if not valid:violations.append({'frame':row['frame'],'reason':'invalid_precision_arrival'})
                if waypoint:
                    accepted=[t for t,n in zip(state.get('station_detection_times_s',[]),state.get('station_detection_counts',[])) if n]
                    if len(set(accepted))<2:violations.append({'frame':row['frame'],'reason':'missing_distinct_station_detections'})
            command=np.asarray(row["command_vw"]);new_plan=plan_id and plan_id not in plans
            station_turn=waypoint and state.get('station_phase') in ('settle','align','observe','reacquire')
            # Zero is still an acceleration-limited motion while braking.
            # Historical audits skipped these rows before reaching the prefix
            # check, hiding the final rejected zero in009/047. A recorded final
            # command gate is an explicit promise to reproduce, even at rest.
            command_check=bool(command.any() or state.get('capture_braking_checked')
                or state.get('command_braking_checked') or 'final_command_gate' in state)
            if not new_plan and not command_check and not station_turn:continue
            with np.load(folder/f"frame_{row['frame']:06d}.npz") as values:
                if startup_anchor is None:startup_anchor=values['map_from_base'][:2,3].copy()
                if manifest['adapter_config'].get('lidar',{}).get('enabled'):
                    from rgbnav.lidar_map import LidarMap
                    grid=LidarMap(manifest['adapter_config'])
                elif manifest.get('implementation')=='our_method_rgb_v6':
                    from rgbnav.online_map import OnlineMap
                    grid=OnlineMap(manifest['adapter_config'])
                else:grid=CurvatureMap(manifest["adapter_config"])
                for name in grid.FIELDS:setattr(grid,name,np.zeros(values["known"].shape,np.float32))
                for name in grid.FIELDS:
                    if name in values:setattr(grid,name,values[name].copy())
                grid.origin=values["origin"].copy();grid.seen=values["known"].astype(np.float32)
                grid.log_odds=values["occupancy_log_odds"].copy();grid.time=row["time_s"]
                grid.uncertainty_m=float(values["pose_uncertainty_m"])
                grid.recent_evidence=values["recent_evidence"].copy();grid.evidence_time=values["evidence_time"].copy()
                if manifest['adapter_config'].get('ray_refinement',{}).get('enabled'):
                    grid.ray_refinement=ray_replay.context(row,values)
                checker=ArcChecker(grid)
                if (manifest['adapter_config'].get('practical_motion',{}).get('enabled')
                        and state.get('initial_scan_complete')):
                    from rgbnav.clearance_recovery import RecoveryChecker
                    checker=RecoveryChecker(grid)
                if state.get('metric_facade_installed') or state.get('inspection_observation_active'):
                    from rgbnav.clearance_recovery import RecoveryChecker
                    checker=RecoveryChecker(grid)
                observation=state.get('inspection_transaction')
                if observation is not None and observation.get('phase')=='observe':
                    from rgbnav.inspection_observation import observation_departure
                    base=values['map_from_base'];actual=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
                    if observation_departure(grid,actual)[0] is None:
                        violations.append({'frame':row['frame'],'reason':'actual_inspection_pose_has_no_checked_departure'})
                if state.get('precision_control_active'):
                    settings=manifest['adapter_config']['axis_docking']
                    quality=row['mapping_state'].get('laser_pose_matching',{})
                    valid_quality=(quality.get('accepted') and quality.get('inliers',0)>=settings.get('precision_min_inliers',120)
                        and quality.get('rmse_m',float('inf'))<=settings.get('precision_max_icp_rmse_m',.012)
                        and quality.get('condition',float('inf'))<=settings.get('precision_max_condition',15.)
                        and 0<=row['time_s']-row['mapping_state']['laser_source_time_s']<=.15)
                    margin=state.get('local_control_margin_m')
                    valid_margin=(margin is not None and margin>=.015 and abs(margin-settings['precision_clearance_m'])<1e-9)
                    if not valid_quality or not valid_margin:
                        violations.append({'frame':row['frame'],'reason':'invalid_precision_laser_certificate'})
                    elif valid_quality and valid_margin:checker.margin=float(margin)
                recovery_margin=state.get('recovery_hard_margin_m')
                if new_plan and recovery_margin is None:
                    recovery_margin=state.get('planner_info',{}).get('recovery_hard_margin_m')
                if recovery_margin is not None:
                    from rgbnav.clearance_recovery import RecoveryChecker
                    checker=RecoveryChecker(grid)
                    checker.margin=float(recovery_margin)
                    practical=manifest['adapter_config'].get('practical_motion',{})
                    if practical.get('current_scan_stop_recovery'):
                        hard=manifest['adapter_config']['navigation_safety']['escape_hard_margin_m']
                        stop=practical['scan_stop_margin_m']
                        if abs(float(recovery_margin)-stop)<1e-9:
                            if np.max(abs(command))>1e-9:
                                violations.append({'frame':row['frame'],'reason':'nonzero_command_in_stop_only_clearance'})
                        elif abs(float(recovery_margin)-hard)>1e-9:
                            violations.append({'frame':row['frame'],'reason':'unconfigured_recovery_clearance'})
                egress=state.get('startup_egress_certificate')
                if egress is not None:
                    from rgbnav.startup_egress import StartupEgressChecker
                    from rgbnav.clearance_recovery import RecoveryChecker
                    configured=manifest['adapter_config'].get('startup_egress',{}).get('enabled')
                    if not configured or state.get('initial_scan_complete') or state.get('task_stage',{}).get('index')!=1:
                        violations.append({'frame':row['frame'],'reason':'startup_permission_outside_stage_one'})
                    if configured:
                        checker=StartupEgressChecker(grid,startup_anchor)
                        if recovery_margin is not None:checker.margin=float(recovery_margin)
                        if egress!=checker.certificate():
                            violations.append({'frame':row['frame'],'reason':'startup_egress_certificate_disagrees_with_config'})
                        maximum=manifest['adapter_config']['startup_egress']['maximum_speed_m_s']
                        if not 0.<=command[0]<=maximum+1e-9:
                            violations.append({'frame':row['frame'],'reason':'startup_egress_speed_or_direction'})
                        startup=state['adaptive_startup'];count=startup.get('relocations',0)
                        if count>startup_routes:
                            from rgbnav.arc_planner import checked_arc_prefix
                            route=np.asarray(startup['relocation_path'])
                            if checked_arc_prefix(checker,route)[1] is not None:
                                violations.append({'frame':row['frame'],'reason':'startup_route_not_body_known_and_collision_free'})
                            if startup.get('relocation_endpoint_full_rotation'):
                                from rgbnav.rotation_clearance import RotationClearance
                                endpoint=RecoveryChecker(grid);endpoint.margin+=.02
                                if manifest['adapter_config']['startup_egress'].get('rotation_unknown_padding'):
                                    endpoint=StartupEgressChecker(grid,startup_anchor);endpoint.margin+=.02
                                    rotation_clear=endpoint.rotation_clear(route[-1,:2])
                                else:rotation_clear=RotationClearance(grid,endpoint).clear(route[-1,:2])
                                if not rotation_clear:
                                    violations.append({'frame':row['frame'],'reason':'startup_endpoint_has_no_full_rotation_certificate'})
                            elif (np.linalg.norm(np.diff(route[:,:2],axis=0),axis=1).sum()>.151
                                    or startup.get('observation_probe_steps',0)>manifest['adapter_config']['startup_egress']['maximum_probe_steps']):
                                violations.append({'frame':row['frame'],'reason':'startup_observation_probe_unbounded'})
                            startup_routes=count
                if waypoint:
                    from rgbnav.waypoint_navigator import RotationPocket,TargetTurnSpace
                    pocket=RotationPocket(grid)
                    directed=manifest['adapter_config']['waypoints'].get('rotation_mode')=='target_sweep'
                    if new_plan and state.get('waypoint_rotation_reserved'):
                        pockets+=1
                        q=state['waypoint_pose']
                        if manifest['adapter_config'].get('hierarchical',{}).get('enabled'):
                            from rgbnav.hierarchical_navigator import HierarchicalNavigator
                            valid=HierarchicalNavigator(manifest['adapter_config']).parking_turn_clear(grid,q,state['waypoint_target_heading_rad'])
                        else:valid=TargetTurnSpace(grid).clear(q,state['waypoint_target_heading_rad']) if directed else pocket.clear(q[:2])
                        if not valid:violations.append({'frame':row['frame'],'reason':'waypoint_has_no_reserved_turn_space'})
                    if station_turn:
                        turn_stations+=1;T=values['map_from_base'];q=[*T[:2,3],np.arctan2(T[1,0],T[0,0])]
                        target=state.get('station_required_turn_heading_rad',state.get('station_target_heading_rad',state.get('waypoint_target_heading_rad')))
                        if (state.get('alignment_control_mode')=='live_prefix_with_braking'
                                or manifest['adapter_config'].get('practical_motion',{}).get('enabled')):
                            # A live controller promises the actually executed
                            # known-free prefix and complete braking tail, not
                            # an unexecuted turn before future observations.
                            valid=bool(checker.batch_poses([q],require_known=True).all())
                        else:valid=TargetTurnSpace(grid).clear(q,target,reserve=False) if directed else pocket.clear(q[:2],reserve=False)
                        if not valid:violations.append({'frame':row['frame'],'reason':'station_actual_pose_has_no_required_turn_space'})
                if new_plan:
                    plans.add(plan_id)
                    plan_checker=checker
                    if (state.get('planner_info',{}).get('planning_margin_m',grid.motion_margin)>grid.motion_margin+1e-9
                            and recovery_margin is None):
                        from rgbnav.planning_clearance import PlanningChecker
                        plan_checker=PlanningChecker(grid)
                    elif (state.get('planner_info',{}).get('planning_clearance_root_fallback')
                            and len(values['path_se2'])>1 and recovery_margin is None):
                        from rgbnav.planning_clearance import PlanningChecker
                        root=values['path_se2'][0]
                        if (PlanningChecker(grid).batch_poses([root],require_known=True).all()
                                or not checker.batch_poses([root],require_known=True).all()):
                            violations.append({'frame':row['frame'],'reason':'invalid_planning_clearance_root_fallback'})
                    if state.get('planner_info',{}).get('inspection_departure_required'):
                        from rgbnav.inspection_observation import observation_departure
                        endpoint=values['path_se2'][-1]
                        if observation_departure(grid,endpoint)[0] is None:
                            violations.append({'frame':row['frame'],'reason':'inspection_endpoint_has_no_checked_departure'})
                    for index,(a,b) in enumerate(zip(values["path_se2"][:-1],values["path_se2"][1:])):
                        angle=math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2]))
                        direction=np.array([math.cos(a[2]+angle/2),math.sin(a[2]+angle/2)])
                        chord=b[:2]-a[:2];distance=float(chord@direction)/float(np.sinc(angle/(2*np.pi)))
                        lateral=abs(float(np.cross(direction,chord)))
                        edges+=1;curved+=int(abs(distance*angle)>1e-8)
                        if lateral>1e-7 or not plan_checker.motion(a,(distance,angle),1.):
                            violations.append({"frame":row["frame"],"plan_id":plan_id,"edge":index,"reason":plan_checker.last_reason,"lateral_error_m":lateral})
                if command_check:
                    prefixes+=1;T=values["map_from_base"];pose=[*T[:2,3],math.atan2(T[1,0],T[0,0])]
                    if state.get('alignment_control_mode')=='live_prefix_with_braking' and recovery_margin is None:
                        from rgbnav.clearance_recovery import RecoveryChecker
                        selected_margin=checker.margin
                        checker=RecoveryChecker(grid) # Ordinary margin, full known-space check.
                        checker.margin=selected_margin
                    valid=checker.controls(pose,command[None],.25)
                    if manifest['adapter_config'].get('practical_motion',{}).get('enabled'):
                        from rgbnav.motion_lease import leased_motion_safe
                        valid=leased_motion_safe(checker,pose,state['safety_previous_velocity_vw'],command)
                    elif manifest['adapter_config'].get('active_exploration',{}).get('enabled') and state.get('live_depth_and_braking_gate'):
                        from rgbnav.depth_safety import reachable_prefix
                        valid=reachable_prefix(checker,pose,state.get('safety_previous_velocity_vw',state['safety_previous_command_vw']),command,state['checked_command_horizon_s'])
                    elif row["reason"]=="initial_panorama":valid=valid or checker.motion(pose,command,.35,observation=True)
                    if manifest['adapter_config'].get('navigation_safety',{}).get('enabled') and row['reason'] in ('startup_clearance_escape','search_clearance_escape'):
                        from rgbnav.depth_safety import clearance_escape
                        valid=clearance_escape(grid,pose,command,previous=state.get('safety_previous_velocity_vw',state.get('safety_previous_command_vw')))
                    if not valid:violations.append({"frame":row["frame"],"command":row["command_vw"],"reason":checker.last_reason})
                    final_gate=state.get('final_command_gate')
                    if final_gate is not None:
                        claimed=np.asarray(final_gate.get('actual_command_vw',[]),float)
                        if claimed.shape!=(2,) or not np.array_equal(claimed,command):
                            violations.append({'frame':row['frame'],'reason':'final_gate_command_does_not_match_executed_output'})
                        if bool(final_gate.get('passed'))!=bool(valid):
                            violations.append({'frame':row['frame'],'reason':'final_command_gate_replay_disagrees',
                                'claimed':final_gate.get('passed'),'replayed':bool(valid)})
        records.append({"case":case["id"],"planning_attempts":len(plans),"edges_checked":edges,
                        "startup_routes_checked":startup_routes,
                        "curved_edges":curved,"active_prefixes_checked":prefixes,"precision_arrivals_checked":arrivals,
                        "reserved_waypoint_disks_checked":pockets,"station_pose_disks_checked":turn_stations,
                        "axis_arrival_source_replay":axis_source_checks,"violations":violations})
    result={"passed":all(not r["violations"] for r in records),"episodes":records,
            "velocity_source":"saved acceleration-limited actuator estimate when present; previous requested command for historical logs",
            "station_turn_contract":"historical full-turn checks preserved; explicitly tagged live alignment checks actual known-free pose, executed prefix and full braking tail",
            "command_prefix_model":"acceleration_ramp_and_braking" if manifest['adapter_config'].get('active_exploration',{}).get('enabled') else "constant_command_and_braking",
            "zero_command_braking_included":True,
            "scope":"Reproduction on original laser-derived online maps; not a proof of full-height physical safety" if manifest["adapter_config"].get("lidar",{}).get("enabled") else "Reproduction on original RGB-derived online maps, including recent free evidence; not a proof of physical safety"}
    write_json(out/args.output_name,result);print(json.dumps(result))
    if not result["passed"]:raise SystemExit(1)


if __name__=="__main__":main()
