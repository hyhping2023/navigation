"""Front-axis parking with safe curved transit and phase-aware progress."""
import math
import numpy as np
from .waypoint_navigator import WaypointNavigator, wrap
from .curvature_map import ArcChecker
from .object_front import front_errors


class FrontAxisNavigator(WaypointNavigator):
    def reset(self):
        super().reset()
        self.front_plan_kind = 'search'
        self.progress_phase = None
        self.phase_start = 0.
        self.phase_anchor = None
        self.phase_progress_time = 0.
        self.active_front = None
        self.recovery_observe = False

    @property
    def alignment(self):
        return self.config['front_alignment']

    def approach_center(self, target, time_s, fine):
        front = target.front_pose(time_s, provisional=True)
        if front is not None and front.get('geometry_ready',front['ready']):
            return np.r_[front['center_xy'], target.center[2]]
        return super().approach_center(target, time_s, fine)

    def approach_goals(self, grid, pose, target, time_s, center):
        front = target.front_pose(time_s, provisional=True)
        if front is None:
            self.front_plan_kind = 'acquire_front_view'
            return super().approach_goals(grid, pose, target, time_s, center)
        c, n = front['center_xy'], front['normal_xy']
        tangent = np.array([-n[1], n[0]])
        checker = ArcChecker(grid); goals = []
        reliable = front.get('geometry_ready',front['ready'])
        self.front_plan_kind = 'front_axis' if reliable else 'verify_front_view'
        offsets = [0., -.025, .025] if reliable else [0., -.2, .2, -.4, .4]
        radii = self.alignment['standoff_candidates_m'] if reliable else [.8, 1., 1.25]
        for distance in radii:
            for lateral in offsets:
                xy = c+distance*n+lateral*tangent
                if not reliable and np.linalg.norm(xy-pose[:2]) < .15:
                    continue
                heading = math.atan2(c[1]-xy[1], c[0]-xy[0])
                if checker.pose(xy, heading, 'move')[0] and self.turn_clear(grid, [*xy, heading], heading):
                    cost = 2.*abs(distance-self.alignment['preferred_standoff_m'])+.5*abs(lateral)
                    goals.append([*xy, heading, cost])
        goals=np.array(goals, float).reshape(-1,4)
        if reliable and len(goals):
            # A farther observation point must not terminate search before an
            # already-known, safe preferred-distance point is approached.
            # Retain alternative standoffs when the nearer footprints do not fit.
            radial=np.abs((goals[:,:2]-c)@n-self.alignment['preferred_standoff_m'])
            goals=goals[radial<=radial.min()+.025]
        return goals

    def station_detection_due(self,time_s):
        return (self.recovery_observe and time_s-self.last_station_check>=.3-1e-8) or super().station_detection_due(time_s)

    def revisit_allowed(self,xy,pose,target,time_s):
        front=target.front_pose(time_s,provisional=True)
        if front is None or not front.get('geometry_ready',front['ready']):return False
        if np.linalg.norm(np.asarray(xy)-pose[:2])<.02:return False
        current=front_errors(front,pose,self.alignment['preferred_standoff_m'])
        candidate=front_errors(front,[*xy,pose[2]],self.alignment['preferred_standoff_m'])
        lateral=self.alignment['lateral_tolerance_m'];distance=self.alignment['distance_tolerance_m']
        score=lambda e:abs(e['lateral_m'])/lateral+abs(e['distance_error_m'])/distance
        return bool(candidate['standoff_m']>0. and abs(candidate['lateral_m'])<=lateral
            and score(candidate)<score(current)-.25)

    def no_station_result(self,grid,pose,target,time_s,info):
        if target.confirmed(time_s):
            error=self.target_bearing(target,pose,time_s)
            heading=wrap(pose[2]+error)
            if self.turn_clear(grid,pose,heading,reserve=False):
                self.recovery_observe=abs(error)<=.055
                info['blocked_station_reobservation']=True
                command=np.zeros(2) if self.recovery_observe else self.turn(ArcChecker(grid),pose,error)
                return self.output(command,'blocked_station_fresh_target_view' if self.recovery_observe else 'blocked_station_face_target',info)
        self.recovery_observe=False
        return super().no_station_result(grid,pose,target,time_s,info)

    def final_position_ready(self, target, pose, time_s, distance):
        front = target.front_pose(time_s)
        if front is None:
            return False
        error = front_errors(front, pose, self.alignment['preferred_standoff_m'])
        return bool(abs(error['lateral_m']) <= self.alignment['lateral_tolerance_m']+1e-8
            and abs(error['distance_error_m']) <= self.alignment['distance_tolerance_m']+1e-8
            and error['standoff_m'] > 0.)

    def arrival_ready(self, target, pose, time_s, distance, bearing):
        front = target.front_pose(time_s)
        if front is None or not self.final_position_ready(target, pose, time_s, distance):
            return False
        error = front_errors(front, pose, self.alignment['preferred_standoff_m'])
        times = front['observation_times_s']
        checks = [t for t, count in self.station_checks if count and t >= self.observe_started
            and any(abs(t-stamp) < 1e-8 for stamp in times)]
        return bool(len(set(checks)) >= 2 and time_s-front['last_seen_s'] < .6
            and abs(error['heading_error_rad']) <= self.alignment['heading_tolerance_rad']
            and abs(error['center_bearing_error_rad']) < .07)

    def target_bearing(self, target, pose, time_s):
        front = target.front_pose(time_s,provisional=True)
        # Fresh complete masks gate ARRIVE, not the direction of the servo.
        # A partial-mask centroid must not pull the camera away from a rigid
        # front center already verified from complete multi-view observations.
        if front is not None and (front.get('geometry_ready',front['ready']) or front['center_complete']):
            return front_errors(front, pose, self.alignment['preferred_standoff_m'])['center_bearing_error_rad']
        return super().target_bearing(target, pose, time_s)

    def alignment_tolerance(self):return .015

    def precision_alignment_state(self,target,pose,time_s):
        front=target.front_pose(time_s,provisional=True)
        if front is None or not front.get('geometry_ready',front['ready']):return None
        error=front_errors(front,pose,self.alignment['preferred_standoff_m'])
        if (abs(error['lateral_m'])>self.alignment['lateral_tolerance_m']+1e-8 or
                abs(error['distance_error_m'])>self.alignment['distance_tolerance_m']+1e-8 or error['standoff_m']<=0.):return None
        return front,error

    def alignment_error(self,target,pose,time_s,bearing):
        precision=self.precision_alignment_state(target,pose,time_s)
        if precision is None:return bearing
        front,error=precision
        offset=wrap(pose[2]+error['center_bearing_error_rad']-front['heading_rad'])
        limit=max(.01,self.alignment['heading_tolerance_rad']-.02)
        desired=front['heading_rad']+np.clip(offset,-limit,limit)
        return wrap(desired-pose[2])

    def observation_alignment_needed(self,target,pose,time_s,bearing):
        precision=self.precision_alignment_state(target,pose,time_s)
        if precision is None:return super().observation_alignment_needed(target,pose,time_s,bearing)
        _,error=precision
        return (abs(error['heading_error_rad'])>self.alignment['heading_tolerance_rad']-.003
            or abs(error['center_bearing_error_rad'])>.05)

    def progress_failure(self, pose, time_s, target):
        phase = self.station_phase
        if phase != self.progress_phase:
            self.progress_phase = phase; self.phase_start = time_s
            self.phase_progress_time = time_s; self.phase_anchor = pose.copy()
            self.phase_best_bearing = abs(self.target_bearing(target, pose, time_s)) if target.confirmed(time_s) else math.inf
        if phase == 'travel':
            if np.linalg.norm(pose[:2]-self.phase_anchor[:2]) >= .03:
                self.phase_anchor = pose.copy(); self.phase_progress_time = time_s
            return time_s-self.phase_progress_time > self.config['lattice']['no_translation_timeout_s']
        if phase in ('align', 'reacquire'):
            error = abs(wrap(self.reacquire_heading-pose[2])) if phase == 'reacquire' else abs(self.target_bearing(target, pose, time_s)) if target.confirmed(time_s) else abs(wrap(self.goal[2]-pose[2]))
            if error < self.phase_best_bearing-.03:
                self.phase_best_bearing = error; self.phase_progress_time = time_s
            # Looking around is progress, but arbitrary spinning is not.
            return (time_s-self.phase_progress_time > self.p['alignment_timeout_s']
                or time_s-self.phase_start > 2*self.p['alignment_timeout_s'])
        return time_s-self.phase_start > self.alignment['station_observation_timeout_s']

    def position_command(self, pose, remaining):
        delta = self.goal[:2]-pose[:2]
        bearing = wrap(math.atan2(delta[1], delta[0])-pose[2])
        reverse = abs(bearing) > math.pi/2 and self.config['execution']['allow_backward']
        error = wrap(bearing-math.pi) if reverse else bearing
        speed = min(.12 if reverse else .18, max(.025, 1.4*(remaining-.025)))
        v = (-speed if reverse else speed)*max(0., math.cos(error))
        if abs(error) > .5:
            v = 0.
        return np.array([v, np.clip(2.5*error, -.7, .7)])

    def step(self, grid, geometry, target, time_s):
        self.active_front = target.front_pose(time_s, provisional=True)
        result = super().step(grid, geometry, target, time_s)
        if self.goal is not None:self.recovery_observe=False
        state = result['controller_state']
        state['front_plan_kind'] = self.front_plan_kind
        state['arrival_contract'] = 'front_axis_distance_normal_heading_and_fresh_views'
        if self.active_front is not None:
            pose = np.r_[geometry.map_from_base[:2, 3],
                math.atan2(geometry.map_from_base[1, 0], geometry.map_from_base[0, 0])]
            state['front_errors'] = front_errors(self.active_front, pose, self.alignment['preferred_standoff_m'])
            state['front_pose_ready'] = self.active_front['ready']
        state['map_roles']['segmentation'] = 'target_front_center_and_semantic_facade_normal'
        return result
