"""Continuous target approach with an owned, non-reentrant terminal stage.

Staging goals are inspection intents only. They never relax the final axis,
freshness, physical footprint, braking, or independent scoring contracts.
"""
import math
import numpy as np

from .arc_planner import checked_arc_prefix
from .active_search import goal_distance_field
from .boundary_docking import target_view_goals
from .curvature_map import ArcChecker
from .checked_connections import checked_inspection_connection
from .docking_region import axis_region_candidates
from .v73_navigator import V73Navigator
from .waypoint_navigator import wrap


class V74Navigator(V73Navigator):
    @property
    def continuous(self):
        return self.config['continuous_docking']

    def reset(self):
        super().reset()
        self.terminal_replan_suppressed = 0
        self.route_reconnections = 0
        self.inspection_history = []
        self.approach_progress_time = None
        self.approach_progress_center = None
        self.approach_best_distance = math.inf
        self.approach_best_target_range = math.inf
        self.approach_distance_field = None
        self.approach_field_origin = None
        self.primary_inspection_only = False
        self.capture_standoff_reselections = 0
        self.region_candidate_count=0
        self.region_selected_complete_routes=0

    def boundary_settings(self):
        return dict(super().boundary_settings(),
            geometry_before_station=self.continuous.get('geometry_before_station',False))

    def accept_support_candidate(self,item):
        if not self.continuous.get('geometry_before_station'):return True
        gap=abs(float(np.asarray(item['normal_xy'])@(
            np.asarray(item['object_center_xy'])-np.asarray(item['center_xy']))))
        return gap<=self.alignment['max_target_facade_gap_m']

    def support_unmeasured(self,t):
        front=self.boundary_front
        if front is None:return False
        if not front.get('raw_C1_plane_refined'):return True
        return bool(self.continuous.get('geometry_before_station') and not front.get('geometry_ready')
            and t-front.get('planning_plane_time_s',-1e6)>self.config['curvature']['maximum_perception_age_s'])

    def record_region_plan(self,selected,complete):
        if (not self.continuous.get('station_region') or not complete or selected is None
                or self.view_goals_override is not None or self.primary_inspection_only
                or self.axis_anchor is None):return
        front=self.axis_anchor
        self.docking_standoff=float((selected[:2]-front['center_xy'])@front['normal_xy'])
        self.docking_station=np.r_[selected[:2],front['heading_rad'],0.]
        self.station_selection_count+=1
        self.region_selected_complete_routes+=1
        self.plan_info.update(station_selected_after_complete_route=True,
            fixed_docking_station=self.docking_station.tolist(),
            region_selected_standoff_m=self.docking_standoff)

    def no_station_result(self,grid,pose,target,time_s,info):
        if (self.continuous.get('progress_aware_blocked_budget')
                and self.station_blocked_since is not None and self.approach_progress_time is not None):
            self.station_blocked_since=max(self.station_blocked_since,self.approach_progress_time)
        return super().no_station_result(grid,pose,target,time_s,info)

    def parking_turn_clear(self,grid,pose,heading,*,reserve=True):
        if (self.continuous.get('checked_inspection_turn')
                and (self.view_goals_override is not None or self.primary_inspection_only)):
            # Inspection already uses a swept known-free route and endpoint
            # braking. Match the direct connection's actual-turn contract;
            # the extra future parking-position reserve belongs to final
            # station intent, not this non-arrival inspection waypoint.
            reserve=False
        return super().parking_turn_clear(grid,pose,heading,reserve=reserve)

    def try_position_capture(self,grid,pose,target,t):
        if super().try_position_capture(grid,pose,target,t):return True
        if (not self.continuous.get('adaptive_capture_standoff') or self.region_captured
                or self.docking_standoff is None):return False
        original=self.docking_standoff
        # A farther station selected earlier must not reject an already-safe,
        # closer centered region. Every attempt keeps the original measured
        # support, full braking, known-space and local-turn capture gates.
        for distance in self.docking['standoffs_m']:
            if distance>=original-1e-8:break
            self.docking_standoff=float(distance)
            if super().try_position_capture(grid,pose,target,t):
                self.capture_standoff_reselections+=1
                front=self.parking_front
                self.docking_station=np.r_[front['center_xy']+distance*front['normal_xy'],front['heading_rad'],0.]
                return True
        self.docking_standoff=original
        return False

    @property
    def terminal_owned(self):
        return self.region_captured or (self.parking and self.station_phase in
            ('settle','align','observe','capture_creep'))

    def update_axis(self, target, time_s):
        # capture_creep belongs to the same terminal transaction as settling,
        # alignment and observation. Only reset/new instruction can unlock it.
        if self.terminal_owned:
            return
        return super().update_axis(target, time_s)

    def _begin_clearance_recovery(self, grid, pose):
        if self.region_captured:
            return False
        return super()._begin_clearance_recovery(grid, pose)

    def rank_support_candidates(self, grid, pose, center, candidates):
        checker = ArcChecker(grid)
        for item in candidates:
            # Check every allowed axial standoff, rather than just the first.
            poses = np.array([np.r_[item['center_xy']+d*item['normal_xy'],item['heading_rad']]
                for d in self.docking['standoffs_m']])
            clear = checker.batch_poses(poses, require_known=True)
            item['station_reservation_available'] = any(ok and self.station_intent_clear(grid,q)
                for ok,q in zip(clear,poses))
        ordered = super().rank_support_candidates(grid,pose,center,candidates)
        # Measured semantic support takes precedence over an unmeasured room
        # edge, even when the latter has a convenient parking footprint.
        return sorted(ordered,key=lambda item:(not item['raw_C1_plane_refined'],
            not item['station_reservation_available']))

    def inspection_goals(self, grid, pose, target, t):
        checker = ArcChecker(grid)
        front = self.axis_anchor or self.boundary_front
        if self.support_unmeasured(t):
            front = None
        goals = []
        if front is not None:
            center,normal = front['center_xy'],front['normal_xy']
            tangent = np.array([-normal[1],normal[0]])
            nearest = float(self.docking['standoffs_m'][0])
            # These include the handoff range and lateral staging areas. An
            # off-axis staging pose remains forbidden as a final arrival.
            for distance in (nearest+self.docking['handoff_distance_error_m']*.5,
                    nearest+self.docking['handoff_distance_error_m'],nearest+.4):
                for lateral in self.continuous['staging_lateral_offsets_m']:
                    xy = center+distance*normal+lateral*tangent
                    heading = math.atan2(center[1]-xy[1],center[0]-xy[0])
                    if .08 <= np.linalg.norm(xy-pose[:2]) <= 2.:
                        gain=self.continuous.get('centered_staging_cost',1.) if front.get('geometry_ready') else 1.
                        goals.append(np.r_[xy,heading,gain*abs(lateral)+distance-nearest])
        generic = target_view_goals(grid,pose,target.center,
            minimum_distance=float(self.docking['standoffs_m'][0]))
        goals.extend(generic)
        if not goals:
            return np.empty((0,4))
        goals = np.asarray(goals,float).reshape(-1,4)
        valid = checker.batch_poses(goals[:,:3],require_known=True)
        self.inspection_history = [(stamp,q) for stamp,q in self.inspection_history
            if t-stamp < self.continuous['view_retry_cooldown_s']]
        for _,previous in self.inspection_history:
            valid &= np.linalg.norm(goals[:,:2]-previous[:2],axis=1) > .20
        goals = goals[valid]
        if len(goals):
            goals[:,3] -= goals[:,3].min()
            if self.approach_distance_field is None:
                center = front['center_xy'] if front is not None else target.center[:2]
                remaining = np.linalg.norm(goals[:,:2]-center,axis=1)
                progress_goals = goals[remaining<=remaining.min()+.10]
                self.approach_distance_field = goal_distance_field(grid,progress_goals)
                self.approach_field_origin = grid.origin.copy()
        return goals

    def candidate_goals(self, grid, pose, target, t):
        if self.view_goals_override is not None:
            goals = self.view_goals_override
            near = bool(len(goals) and np.min(np.linalg.norm(goals[:,:2]-pose[:2],axis=1))
                <= self.h['fine_planning_distance_m'])
            return goals,near
        self.primary_inspection_only = bool(self.axis_anchor is None or self.support_unmeasured(t))
        if self.primary_inspection_only:
            self.front_plan_kind = 'semantic_target_inspection_until_measured_support'
            return self.inspection_goals(grid,pose,target,t),False
        if self.continuous.get('station_region'):
            front=target.front_pose(t,provisional=True)
            if front is not None:
                if self.docking_station is not None:
                    q=self.docking_station
                    if self.station_intent_clear(grid,q[:3]):
                        self.station_invalid_since=None
                        return q[None,:].copy(),np.linalg.norm(q[:2]-pose[:2])<=self.h['fine_planning_distance_m']
                    if self.station_invalid_since is None:self.station_invalid_since=t
                    if t-self.station_invalid_since<self.docking['station_invalid_hold_s']:
                        return np.empty((0,4)),True
                    self.docking_station=None
                goals,rejected=axis_region_candidates(grid,front,self.docking,self.alignment,
                    lambda q:self.station_intent_clear(grid,q))
                self.region_candidate_count=len(goals);self.candidate_rejections=rejected
                actual=self.actual_target or target
                near=bool(len(goals) and np.min(np.linalg.norm(goals[:,:2]-pose[:2],axis=1))<=self.h['fine_planning_distance_m']
                    and actual.confirmed(t) and front.get('geometry_ready'))
                self.front_plan_kind='axis_region_pending_route_feasibility'
                return goals,near
        return super().candidate_goals(grid,pose,target,t)

    def direct_axis_route(self, grid, pose, goals):
        if self.view_goals_override is not None or self.primary_inspection_only:
            route = checked_inspection_connection(grid,pose,goals)
            if route is not None:
                return route
        if self.continuous.get('station_region') and len(goals)>1:
            # Try complete checked routes before graph search, without
            # committing the first merely empty standing footprint.
            order=np.argsort(goals[:,3]+np.linalg.norm(goals[:,:2]-pose[:2],axis=1))
            for index in order[:24]:
                route=super().direct_axis_route(grid,pose,goals[index:index+1])
                if route is not None and route[1]:return route
            return None
        return super().direct_axis_route(grid,pose,goals)

    def rolling_ready(self, pose):
        # Finish the selected camera-facing turn at an inspection endpoint.
        # Zero remaining XY arclength does not mean a final yaw edge is done.
        if (self.using_target_view and len(self.path_se2)>1
                and np.linalg.norm(self.path_se2[-1,:2]-self.path_se2[-2,:2])<1e-8
                and self.controller.cursor<len(self.path_se2)-1
                and abs(wrap(self.path_se2[-1,2]-pose[2]))>self.forward['turn_tolerance_rad']):
            return False
        return super().rolling_ready(pose)

    def replan(self, grid, pose, target, time_s, *, docking=False):
        if self.terminal_owned:
            self.terminal_replan_suppressed += 1
            return
        blocked_since = self.station_blocked_since
        if self.using_target_view and self.plan_complete and self.goal is not None:
            if np.linalg.norm(self.goal[:2]-pose[:2]) < .18:
                self.inspection_history.append((time_s,self.goal.copy()))
        super().replan(grid,pose,target,time_s,docking=docking)
        if self.using_target_view:
            # A reachable observation prefix is not a reachable docking route.
            self.station_blocked_since = time_s if blocked_since is None else blocked_since
        elif self.primary_inspection_only and self.goal is not None:
            self.using_target_view = True
            self.goal_role = 'target_reobservation'
            self.target_view_transits += 1
            self.parking = False
            self.parking_anchor = self.parking_front = None
            self.station_reserved = False

    def resume_route_after_braking(self, grid, pose):
        if self.goal is None or len(self.path_se2) < 2:
            return False
        checker = ArcChecker(grid)
        first = min(self.controller.cursor+1,len(self.path_se2)-1)
        for index in range(first,min(first+4,len(self.path_se2))):
            q = self.path_se2[index]
            delta = q[:2]-pose[:2]
            distance = float(np.linalg.norm(delta))
            if distance > .30 or delta@np.array([math.cos(pose[2]),math.sin(pose[2])]) < -.01:
                continue
            connector = [pose.copy()]
            if distance > 1e-6:
                heading = math.atan2(delta[1],delta[0])
                connector.extend((np.r_[pose[:2],heading],np.r_[q[:2],heading]))
            connector.append(q.copy())
            path = np.vstack((connector,self.path_se2[index+1:]))
            if not checker.batch_poses(path,require_known=True).all():
                continue
            checked,rejected = checked_arc_prefix(checker,path)
            if rejected is not None:
                continue
            self.path_se2 = checked
            self.path = checked[:,:2]
            self.plan_start = pose.copy()
            self.controller.reset()
            self.route_reconnections += 1
            self.plan_info = dict(self.plan_info, stopped_pose_route_reconnected=True,
                connector_and_remaining_sweep_checked=True)
            return True
        return False

    def approach_distance(self, grid, pose):
        if self.approach_distance_field is not None:
            cell = np.floor((pose[:2]-self.approach_field_origin)/grid.resolution).astype(int)
            if np.all(cell>=0) and np.all(cell<self.approach_distance_field.shape):
                distance = float(self.approach_distance_field[tuple(cell)])
                if math.isfinite(distance):
                    return distance
        return float(np.linalg.norm(pose[:2]-self.approach_progress_center))

    def output(self, command, reason, info, *, failure=None, terminal=False):
        if (self.scan_complete and self.pursuit_active and not self.region_captured
                and self._pose is not None and self.axis_anchor is not None):
            if self.approach_progress_center is None:
                center=getattr(self.actual_target,'center',None)
                self.approach_progress_center=(np.asarray(center[:2]).copy()
                    if self.continuous.get('progress_target_range') and center is not None
                    else self.axis_anchor['center_xy'].copy())
            distance = self.approach_distance(self._grid,self._pose)
            target_range=float(np.linalg.norm(self._pose[:2]-self.approach_progress_center))
            supported=abs(self.last_command[0])>=.015
            initial=self.approach_progress_time is None
            geodesic_progress=distance < self.approach_best_distance-self.continuous['progress_distance_m']
            target_progress=bool(self.continuous.get('progress_target_range') and
                target_range < self.approach_best_target_range-self.continuous['progress_distance_m'])
            if initial or ((supported or not self.continuous.get('progress_target_range')) and (geodesic_progress or target_progress)):
                if geodesic_progress:self.approach_best_distance=distance
                if target_progress:self.approach_best_target_range=target_range
                self.approach_progress_time = self.time_s
            if (self.using_target_view and self.time_s-self.approach_progress_time
                    >= self.continuous['approach_timeout_s'] and not terminal and failure is None):
                command = [0.,0.]
                reason = 'target_approach_exhausted_without_translation_progress'
                failure = 'docking_route_blocked'
        info.update(terminal_goal_owned=self.terminal_owned,
            terminal_replans_suppressed=self.terminal_replan_suppressed,
            stopped_route_reconnections=self.route_reconnections,
            docking_route_unavailable_since_s=self.station_blocked_since,
            approach_last_progress_s=self.approach_progress_time,
            approach_best_target_range_m=(self.approach_best_target_range if math.isfinite(self.approach_best_target_range) else None),
            capture_standoff_reselections=self.capture_standoff_reselections,
            axis_region_candidate_count=self.region_candidate_count,
            axis_region_complete_route_selections=self.region_selected_complete_routes,
            staging_pose_is_not_arrival=True)
        return super().output(command,reason,info,failure=failure,terminal=terminal)
