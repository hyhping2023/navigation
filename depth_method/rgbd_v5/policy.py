"""Prefer an observed approach side on a return transfer; v4 owns current target confirmation."""
from dataclasses import dataclass, replace
import math

import numpy as np
from femto_dev.navigation import NativeFrame
from rgbdnav.planning import wrap
from rgbd_v3.transit_clearance import margin, path_deviation
from rgbd_v3.transit_following import speed_cap
from rgbd_v4.navigation_core import NavigationPolicy
from .inventory import vocabulary
from .memory import SemanticRayMap, Sighting


@dataclass(frozen=True)
class SurveyFrame(NativeFrame):
    survey = True


class SurveyWorker:
    """Schedule on capture time. Consume masks only with their originating RGB-D frame."""
    def __init__(self, worker, policy):
        self.worker = worker
        self.policy = policy
        self.period = float(vocabulary()['period_s'])
        self.last = -math.inf

    def __getattr__(self, name):
        return getattr(self.worker, name)

    def submit(self, source):
        frame = source.frame
        if self.policy.stage in (1, 2) and frame.time_s - self.last >= self.period - 1e-8:
            source = replace(source, frame=SurveyFrame(frame.rgb, frame.depth_m, frame.time_s,
                             frame.rgb_time_s, frame.depth_time_s, frame.sequence, frame.motion_samples))
            if self.worker.submit(source):
                self.last = frame.time_s
                return True
            return False
        return self.worker.submit(source)

    def poll(self):
        results = self.worker.poll()
        for result in results:
            inventory = getattr(result.get('detections'), 'inventory', None)
            source = result['source']
            if inventory is not None and source.frame.time_s <= self.policy.grid.time + 1e-8:
                self.policy.grid.semantic_memory.observe(source, inventory, self.policy.adapter,
                                                         self.policy.odometry, survey=True)
        return results


class MemoryNavigationPolicy(NavigationPolicy):
    # Sensor-space stopping threshold, inside the practical 25 cm upper bound.
    sink_stop_gap_m = .24

    def _initialize_goal(self):
        self.v4 = self.config['development']['stage2_navigation']['v4']
        if self.category == 'sink':
            self.v4 = dict(self.v4, endpoint_target_tolerance_m=self.sink_stop_gap_m - self.v4['desired_gap_m'])
        super()._initialize_goal()

    def __init__(self, config, category, detector=None, peek_side=0):
        super().__init__(config, category, detector, peek_side)
        if self.semantic_worker is not None:
            self.semantic_worker = SurveyWorker(self.semantic_worker, self)
        self.recall = None
        self.tried = set()
        self.no_route = {}
        self.recall_events = []
        self.saved_goal_epoch = None
        self.recalled_instance = None

    def _make_grid(self, config, odometry):
        return SemanticRayMap(config, odometry)

    def reset_goal_observation(self, category):
        super().reset_goal_observation(category)
        self.recall = None
        self.tried = set()
        self.no_route = {}
        self.recall_events = []
        self.recalled_instance = None
        # Freeze prior observations for this transfer while the map keeps receiving surveys.
        self.prior_sights = [(index, sight) for index, sight in enumerate(self.grid.semantic_memory.entries)
                             if sight.label == category]

    def _release_recall(self, frame, reason):
        if self.recall is None:
            return
        self.recall_events.append(dict(event=reason, sequence=frame.sequence, time_s=frame.time_s,
                                       source_sequence=self.recall['sight'].sequence))
        if reason == 'memory_route_invalidated':
            index = self.recall['index']
            self.tried.discard(index)
            self.no_route[index] = self.recall['map_key']
        self.recall = None
        self.transit_path = self.transit_role = self.route_tracking = self._signed_path = None
        self._reverse_route = False

    def _choose_recall(self, frame, pose):
        routes = self._planning_circle()
        options = []
        tolerance = self.op['target_endpoint_tolerance_m']
        # The planner depends on the blocked cells, the start location and the SLAM graph.
        # An unchanged failed query costs no additional A* search.
        map_key = (hash(routes.base.blocked.tobytes()), tuple(routes.base.cell(pose)),
                   self.odometry.correction_revision)
        for index, sight in self.prior_sights:
            if index in self.tried or self.no_route.get(index) == map_key:
                continue
            origin, _, center = sight.resolve(self.odometry)
            viewpoints = [origin]
            if center is not None:
                delta = origin - center
                radius = self.op['transfer_observation_radius_m']
                distance = np.linalg.norm(delta)
                if distance > tolerance:
                    near_view = center + (radius - tolerance) * delta / distance
                    viewpoints = [near_view, origin] if distance > radius else [origin, near_view]
            candidates = [(point, False) for point in viewpoints]
            service = self.grid.semantic_memory.service_view(index, self.odometry)
            if service is not None and center is not None:
                parked = np.asarray(service['parked'])
                heading = np.array([math.cos(parked[2]), math.sin(parked[2])])
                radius = self.op['transfer_observation_radius_m'] - tolerance
                candidates = [(np.asarray(service['approach'][:2]), True),
                              (center - radius * heading, True)] + candidates
            for point, from_service in candidates:
                if not routes.clear(point):
                    continue
                local = np.linalg.norm(pose[:2] - point) <= tolerance
                path = None if local else routes.plan(pose, point)
                if not local and path is None:
                    continue
                length = 0. if local else np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
                options.append((not from_service, center is None, float(length), -sight.observations,
                                index, sight, path, point.copy(), service))
                break
            else:
                self.no_route[index] = map_key
        if not options:
            return False
        ordinary, _, _, _, index, sight, path, point, service = min(options, key=lambda row: row[:5])
        self.tried.add(index)
        self.recall = dict(index=index, sight=sight, following=path is not None, waiting=None,
                           correction=self.odometry.correction_revision, map_key=map_key)
        self.transit_path, self.transit_role = path, 'v5_memory'
        self.route_tracking = self._signed_path = None
        self._reverse_route = False
        self.recall_events.append(dict(event='memory_selected', label=sight.label, sequence=frame.sequence,
            time_s=frame.time_s, source_sequence=sight.sequence, source_time_s=sight.stamp, viewpoint=point.tolist(), from_service=not ordinary,
            service_sequence=None if ordinary else service['sequence']))
        return True

    def _transfer_travel(self, frame, pose, stopped):
        if self.recall is None and self.target.fix is not None:
            # A detection from across the workstation does not erase a previously
            # demonstrated approach side. Give that route a chance before live docking.
            if self.transfer_source is None and any(
                    i not in self.tried and i in self.grid.semantic_memory.service_poses
                    for i, _ in getattr(self, 'prior_sights', ())):
                self._choose_recall(frame, pose)
        if self.transfer_source is not None or (self.recall is None and self.target.fix is not None):
            self._release_recall(frame, 'live_transfer_started')
            return super()._transfer_travel(frame, pose, stopped)
        if not self.leg or not getattr(self, 'prior_sights', ()):
            return super()._transfer_travel(frame, pose, stopped)
        if self.recall is None:
            if all(index in self.tried for index, _ in self.prior_sights):
                return super()._transfer_travel(frame, pose, stopped)
            if not self._choose_recall(frame, pose):
                return super()._transfer_travel(frame, pose, stopped)
        recall = self.recall
        if recall['correction'] != self.odometry.correction_revision:
            self.tried.discard(recall['index'])
            self._release_recall(frame, 'replan_after_graph_correction')
            return np.zeros(2)
        if ((recall['following'] and self.transit_path is None) or self.transit_role != 'v5_memory' or not self._refresh_circle().clear(pose)):
            self._release_recall(frame, 'memory_route_invalidated')
            return np.zeros(2)
        path = self.transit_path
        if path is not None:
            speed = speed_cap(margin(self._refresh_circle(), pose), self.v3['transit_speed_m_s'],
                              self.v3['clearance_following'])
            command, done = self._transit_command(pose, path, speed,
                endpoint_tolerance=self.op['target_endpoint_tolerance_m'], lookahead=.2)
            if not done:
                if path_deviation(pose, path) > self._route_deviation_limit() or not self._gate(pose, command):
                    self._release_recall(frame, 'memory_route_blocked')
                    return np.zeros(2)
                if (command[0] and self.odometry.stationary_rotation and
                        not self.odometry.translation_handover_ready(frame)) or self._waiting_for_pivot_reference(command):
                    return np.zeros(2)
                self.status = 'v5_travel_to_remembered_view'
                return command
            recall['following'] = False
            self.transit_path = self.route_tracking = self._signed_path = None
            self._reverse_route = False
        _, bearing, center = recall['sight'].resolve(self.odometry)
        if center is not None:
            bearing = math.atan2(center[1] - pose[1], center[0] - pose[0])
        error = wrap(bearing - pose[2])
        if abs(error) > self.op['staging_yaw_rad']:
            if abs(self.current_applied[0]) > .005:
                return np.zeros(2)
            speed = self.v4['center_angular_speed_rad_s']
            command = np.array([0., np.clip(1.5*error, -speed, speed)])
            if self._waiting_for_pivot_reference(command):
                return np.zeros(2)
            if not self._gate(pose, command):
                self._release_recall(frame, 'memory_turn_blocked')
                return np.zeros(2)
            self.status = 'v5_face_remembered_object'
            return command
        self.status = 'v5_wait_for_current_sam'
        if stopped:
            if self.target.fix is not None:
                self.recalled_instance = recall['index']
                self._release_recall(frame, 'current_target_acquired')
                self.recall_events[-1]['confirmation_source_sequence'] = int(self.target.fix['sequence'])
                return super()._transfer_travel(frame, pose, stopped)
            if recall['waiting'] is None:
                recall['waiting'] = frame.time_s
            elif frame.time_s - recall['waiting'] >= self.op['staging_observe_s']:
                self._release_recall(frame, 'memory_view_unconfirmed')
        return np.zeros(2)

    def _front_update_transfer_observation(self, frame, pose, stopped):
        super()._front_update_transfer_observation(frame, pose, stopped)
        if self.transfer_required or not stopped or self.recalled_instance is None:
            return
        memory = self.grid.semantic_memory
        index = self.recalled_instance
        service = memory.service_view(index, self.odometry)
        if service is None:
            return
        _, _, center = memory.entries[index].resolve(self.odometry)
        if (center is None or np.linalg.norm(self.target.latest_center()[:2] - center) > memory.radius
                or np.linalg.norm(pose[:2] - service['approach'][:2]) > self.op['target_endpoint_tolerance_m']):
            return
        # The parent just confirmed both the current target and its measured front.
        # At the demonstrated entry XY, resume its ordinary stage-two orientation.
        self.staging_orientation = dict(started_s=frame.time_s, observe_since_s=None)
        self._transfer_event('remembered_entry_reoccupied', frame,
                             service_sequence=service['sequence'], source_sequence=self.target.fix['sequence'])

    def step_native(self, frame, applied_vw=(0., 0.)):
        packet = super().step_native(frame, applied_vw)
        memory = self.grid.semantic_memory
        if self.status == 'arrived_rgbd_confirmed' and self.saved_goal_epoch != self.epoch:
            source = self.target.source
            if source is not None and self.target.fix is not None:
                point = source['point'].copy()
                sight = Sighting(self.category, source['anchor'], source['pose'].copy(),
                    self.target.fix['sequence'], self.target.fix['time_s'], math.atan2(point[1], point[0]),
                    point, float(self.target.fix.get('score', 1.)))
                parked = dict(anchor=int(self.odometry.anchor_id), pose=self.grid.current_pose.tolist(),
                              sequence=frame.sequence)
                records = self.entry_history.records
                memory.remember_arrival(sight, self.odometry, records[0] if records else parked, parked)
            self.saved_goal_epoch = self.epoch
        packet['v5'] = dict(surveys=memory.surveys, object_count=len(memory.entries),
                            recall_active=self.recall is not None, events=list(self.recall_events))
        return packet
