"""Select a measured, reachable source pose without translating or reversing."""
import math
import numpy as np
from rgbdnav.planning import wrap


def choose_terminal_pose(tracker,checker,pose,reference,goal):
    settings=tracker.config['development']['stage2_navigation']
    staged=settings.get('depth_v2',{}).get('staged_approach',{})
    choice=staged.get('forward_terminal_pose_choice',{})
    turn=getattr(tracker,'departure_turn_settings',None)
    if (not choice.get('enabled',False) or tracker.category not in choice['categories'] or
            turn is None or not reference.ever_qualified or
            reference.terminal_selections>=choice['maximum_selections']):return None
    if goal is None or tracker.fix is None:return None
    pose=np.asarray(pose);goal=np.asarray(goal)
    if np.linalg.norm(goal[:2]-pose[:2])>choice['maximum_goal_distance_m']:return None
    forward=np.array([math.cos(goal[2]),math.sin(goal[2])]);left=np.array([-forward[1],forward[0]])
    delta=goal[:2]-pose[:2];along=float(delta@forward);lateral=float(delta@left)
    long_tolerance=staged['source_departure']['longitudinal_tolerance_m']
    lateral_tolerance=staged['close_precision']['lateral_tolerance_m']
    unreachable=(along < -long_tolerance or along<=long_tolerance and abs(lateral)>lateral_tolerance)
    if not reference.terminal_choice_pending and not unreachable:return None
    observer=tracker.current_support
    support=observer.planning_geometry(tracker.fix)
    if (not tracker.confirmed(observer.now) or support is None or
            support.get('geometry_kind')!='observed_outer_support' or
            support.get('consistent_observations',0)<3 or support.get('target_extent') is None):return None
    normal=np.asarray(support['normal']);tangent=np.array([-normal[1],normal[0]])
    surface=np.asarray(support['surface']);relative=pose[:2]-surface[:2]
    front=max(b['center'][0]+b['size'][0]/2 for b in tracker.config['robot']['collision_boxes_base'])
    standoff=float(relative@normal-front);offset=float(relative@tangent)
    # The new continuous choice stays inside the existing source-candidate
    # envelope; it never widens the finite target or the permitted distances.
    if not min(turn['standoffs_m'])<=standoff<=max(turn['standoffs_m']):return None
    if abs(offset)>max(abs(x) for x in settings['docking']['tangent_offsets_m']):return None
    old_normal=np.asarray(tracker.fix['normal']);old_tangent=np.array([-old_normal[1],old_normal[0]])
    old_surface=np.asarray(tracker.fix['surface'])[:2]
    endpoints=np.array([old_surface+old_tangent*(v-old_surface@old_tangent)
        for v in tracker.fix['finite_edge_tangent_interval_m']])
    bounds=sorted(endpoints@tangent)
    if not bounds[0]<=pose[:2]@tangent<=bounds[1]:return None
    chosen=pose.copy();chosen[2]=math.atan2(-normal[1],-normal[0])
    endpoint=checker.assess(chosen)
    if not endpoint['valid']:return None
    rotation=wrap(chosen[2]-pose[2]);duration=abs(rotation)/turn['rate_rad_s']
    if duration>0 and not checker.motion(pose,[0.,math.copysign(turn['rate_rad_s'],rotation)],duration):return None
    from femto_dev.stage2_docking3d import DockingCandidates
    direction=DockingCandidates.departure_turn(checker,chosen,turn)
    if direction is None:return None
    if not reference.terminal_choice_pending:
        reference.terminal_choice_trigger=dict(previous_goal_se2=goal.tolist(),along_m=along,lateral_m=lateral,
            map_revision=checker.grid.revision,time_s=checker.grid.time)
    item=dict(status='certified_endpoint',goal_se2=chosen.tolist(),standoff_m=standoff,tangent_offset_m=offset,
        source_sequence=max(int(tracker.fix['sequence']),int(support['sequence'])),
        source_time_s=max(float(tracker.fix['time_s']),float(support['time_s'])),
        semantic_source_sequence=int(tracker.fix['sequence']),current_support_used=True,
        support_source_sequence=int(support['sequence']),support_source_time_s=float(support['time_s']),
        map_revision=checker.grid.revision,occupied_voxels=0,route_certified=False,
        missing_volume=checker.diagnostic(endpoint),body_endpoint_clear=True,
        departure_turn_direction=direction,departure_turn_angle_rad=turn['angle_rad'],
        departure_turn_map_revision=checker.grid.revision,departure_motion_authorized=False,
        forward_terminal_pose_choice=True,terminal_choice_index=reference.terminal_selections+1,
        previous_goal_error_along_m=along,previous_goal_error_lateral_m=lateral,
        terminal_choice_trigger=reference.terminal_choice_trigger,
        terminal_rotation_start_se2=pose.tolist(),terminal_rotation_rad=rotation,
        terminal_rotation_sweep_certified=True,terminal_rotation_proposal_map_revision=checker.grid.revision,
        terminal_rotation_proposal_time_s=checker.grid.time,terminal_rotation_motion_authority=False,
        terminal_choice_writes_free_map=False,
        terminal_choice_motion_authority=False)
    tracker.selected_parameters=(standoff,offset)
    return item,chosen
