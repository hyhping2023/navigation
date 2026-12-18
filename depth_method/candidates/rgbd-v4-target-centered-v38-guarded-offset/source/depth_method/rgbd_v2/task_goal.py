"""Separate the observed object, robot docking pose and active planning waypoint."""
import numpy as np
from rgbdnav.planning import wrap

REVISION = 'rgbd-v2-two-plane-task-dev-v2'


def pose_or_none(value):
    if value is None: return None
    a = np.asarray(value, float)
    return a.tolist() if a.shape == (3,) and np.isfinite(a).all() else None


def task_goal_summary(packet, target_memory_s):
    fix = packet.get('measured_target') or {}
    now = packet['observation_time_s']; seq = packet['observation_sequence']
    age = now-fix.get('time_s', -np.inf)
    known = bool(packet.get('target_identity_anchor') and fix.get('finite_surface_validated') and
        0 <= age < target_memory_s and 0 <= fix.get('sequence', seq+1) <= seq and
        pose_or_none(fix.get('center')) is not None)
    assessment = packet.get('docking_candidate_assessment') or {}
    action = packet.get('action_goal_assessment') or {}
    docking = pose_or_none(assessment.get('goal_se2', packet.get('measured_goal_se2'))) if known else None
    waypoint = pose_or_none(action.get('planning_goal_se2'))
    role = action.get('planning_goal_role')
    # A remembered target which expired cannot keep an old target waypoint
    # alive in the public task description. Exploration never becomes arrival.
    if not known and role and role.startswith('target'): waypoint = None; role = None
    route = packet.get('stage2_route') or {}
    query = pose_or_none(route.get('query_goal_se2'))
    current = bool(route.get('map_revision') == packet.get('map_revision') and not route.get('proposal_only'))
    matches_waypoint = bool(query is not None and waypoint is not None and np.allclose(query, waypoint, atol=1e-6, rtol=0))
    complete = bool(current and matches_waypoint and route.get('complete') and route.get('route_certified'))
    final_pose = bool(complete and docking is not None and
        np.linalg.norm(np.asarray(query[:2])-docking[:2]) <= 1e-6 and
        abs(wrap(query[2]-docking[2])) <= 1e-6 and route.get('requires_goal_yaw'))
    return dict(category=packet['goal_category'],
        target_state=('visible_confirmed' if packet.get('target_confirmed') else 'remembered_measured') if known else 'not_localized',
        object_center_xyz=pose_or_none(fix.get('center')) if known else None,
        measured_surface_xyz=pose_or_none(fix.get('surface')) if known else None,
        measured_surface_normal_xy=fix.get('normal') if known else None,
        semantic_source_sequence=fix.get('sequence') if known else None,
        semantic_source_time_s=fix.get('time_s') if known else None,
        semantic_age_s=age if known else None,
        docking_pose_se2=docking,
        front_standoff_m=assessment.get('standoff_m') if docking is not None else None,
        planning_waypoint_se2=waypoint, planning_role=role,
        route_matches_current_waypoint=matches_waypoint, route_on_current_map=current,
        waypoint_route_complete=complete, docking_pose_route_complete=final_pose,
        route_completion_is_task_completion=False, motion_authority=False,
        task_status=packet.get('status'), task_stage=packet.get('stage'))
