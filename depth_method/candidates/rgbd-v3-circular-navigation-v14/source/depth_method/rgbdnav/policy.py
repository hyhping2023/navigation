"""Camera-only three-stage V1 with explicit observability failure and expiring commands.

Reuse v8final's exact command-lease/braking mathematics, not its C1 geometry,
startup visibility predictor, saved maps, poses, or experiment scores.
"""
import math
from pathlib import Path
import sys
import uuid
import numpy as np
from .contracts import base_from_optical, project_depth
from .odometry import RGBDOdometry
from .visibility_map import VisibilityMap, DepthSweep
from .planning import SE2Planner, advance, sweep, wrap
from .targets import TargetTracker

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'our_method'))
from rgbnav.motion_lease import leased_motion_safe, CommandLease


class ViewCoverage:
    def __init__(self, config):
        self.config = config; self.covered = np.zeros(config['startup']['coverage_bins'], bool)
        self.origin = None; self.last_sequence = -1

    def update(self, frame, pose, stopped):
        if frame.sequence <= self.last_sequence: raise ValueError('Duplicate panorama observation')
        self.last_sequence = frame.sequence
        if self.origin is None or np.linalg.norm(pose[:2]-self.origin) > self.config['startup']['same_viewpoint_translation_m']:
            self.origin = pose[:2].copy(); self.covered[:] = False
        if not stopped: return
        points = project_depth(frame.depth_m, self.config['camera'], stride=4)
        if not len(points): return
        # Count real observed horizontal ray bearings, not commanded body yaw.
        directions = points @ base_from_optical(self.config['camera'])[:3, :3].T
        angle = np.arctan2(directions[:, 1], directions[:, 0]) + pose[2]
        bins = np.floor(np.mod(angle, 2*np.pi) / (2*np.pi) * len(self.covered)).astype(int)
        self.covered |= np.bincount(bins, minlength=len(self.covered)) >= self.config['startup']['min_pixels_per_bin']

    @property
    def fraction(self): return float(self.covered.mean())


class DepthPolicy:
    def __init__(self, config, category, detector=None, epoch=None):
        self.config = config; self.category = category; self.detector = detector
        self.odometry = RGBDOdometry(config); self.grid = VisibilityMap(config)
        self.checker = DepthSweep(self.grid); self.planner = SE2Planner(config)
        self.coverage = ViewCoverage(config); self.target = TargetTracker(config, category)
        self.epoch = epoch or uuid.uuid4().hex; self.stage = 1; self.terminal = False
        self.status = 'startup'; self.started = None; self.previous_pose = None; self.previous_time = None
        self.last_detection_s = -math.inf; self.blocked_since = None; self.action = None
        self.total_translation = self.reverse_distance = self.peek_rotation = 0.
        self.moves = self.reverse_moves = self.peeks = 0; self.last_mode = None
        self.arrival_frames = []; self.last_arrival_target_sequence = -1

    def _lease_safe(self, pose, applied, command):
        if self.stage == 1:
            # Conservative upper bounds for hold + complete braking, also for an early stop.
            e = self.config['execution']; p = self.config['startup']
            velocity = np.maximum(np.abs(applied), np.abs(command))
            hold = e['command_lease_s'] + 1/e['control_hz']
            delta = np.asarray(e['max_command_delta_per_control'])
            tails = np.ceil(velocity/delta) / e['control_hz']
            translation = velocity[0] * (hold + tails[0])
            rotation = velocity[1] * (hold + tails[1])
            if self.total_translation + translation > p['total_translation_m']: return False
            if np.linalg.norm(pose[:2]) + translation > p['radius_m']: return False
            if min(applied[0], command[0]) < 0 and self.reverse_distance + translation > p['reverse_distance_m']: return False
            if self.last_mode == 'startup_peek' and self.peek_rotation + rotation > p['max_peek_rotation_rad']: return False
        return leased_motion_safe(self.checker, pose, applied, command)

    def _startup(self, frame, pose, applied, stopped):
        p = self.config['startup']; elapsed = frame.time_s - self.started
        if (elapsed >= p['limit_s'] or self.total_translation > p['total_translation_m'] or
                self.reverse_distance > p['reverse_distance_m'] or np.linalg.norm(pose[:2]) > p['radius_m']):
            self.status = 'startup_budget_exhausted'; self.terminal = True; return np.zeros(2)
        if self.coverage.fraction >= p['required_coverage_fraction'] and stopped:
            self.stage = 2; self.action = None; self.blocked_since = None
            self.status = 'panorama_handover'; return np.zeros(2)
        if self.action is not None:
            start, command, duration, mode = self.action
            moved = np.linalg.norm(pose[:2]-start[:2]); turned = abs(wrap(pose[2]-start[2]))
            achieved = turned >= abs(command[1])*duration-.015 if abs(command[0]) < 1e-8 else moved >= abs(command[0])*duration-.003
            if not achieved:
                if self._lease_safe(pose, applied, command):
                    self.status = mode; return np.asarray(command)
                self.action = None; self.status = 'startup_sweep_changed'; return np.zeros(2)
            self.action = None; self.status = 'startup_stop_and_observe'; return np.zeros(2)
        if not stopped:
            self.status = 'startup_settle'; return np.zeros(2)
        # A full turn is tested before adopting panorama turns. In constrained
        # starts, jointly compare peeks/forward/reverse using actual current evidence.
        circle = [np.array([*pose[:2], wrap(pose[2]+a)]) for a in np.linspace(0, 2*np.pi, 145)]
        full_turn = self.checker.batch_poses(circle).all()
        candidates = []
        if full_turn:
            candidates.append(((0., .3), 1.5, 'startup_panorama'))
        else:
            if self.peeks < p['max_peeks'] and self.peek_rotation + .16 <= p['max_peek_rotation_rad']:
                candidates += [((0., .2), .6, 'startup_peek'), ((0., -.2), .6, 'startup_peek')]
            if self.moves < p['max_moves'] and self.total_translation + .05 <= p['total_translation_m']:
                candidates.append(((.04, 0.), .75, 'startup_forward_viewpoint'))
                if self.reverse_moves < p['max_reverse_moves'] and self.reverse_distance + .04 <= p['reverse_distance_m']:
                    candidates.append(((-.03, 0.), .67, 'startup_reverse_viewpoint'))
        certified = []
        for command, duration, mode in candidates:
            endpoint = advance(pose, command, duration)
            if np.linalg.norm(endpoint[:2]) > p['radius_m']-.015: continue
            if not sweep(self.checker, pose, command, duration) or not self._lease_safe(pose, applied, command): continue
            # Prediction ranks actions only; it never writes free map evidence.
            bearing = endpoint[2]; n = len(self.coverage.covered)
            angles = (np.arange(n)+.5)*2*np.pi/n
            difference = np.abs(np.arctan2(np.sin(angles-bearing), np.cos(angles-bearing)))
            half_fov = math.atan(self.config['camera']['width'] / (2*self.config['camera']['K'][0][0]))
            gain = int((~self.coverage.covered & (difference < half_fov)).sum())
            certified.append((gain + (0.1 if command[0] else 0), command, duration, mode))
        if certified:
            _, command, duration, mode = max(certified, key=lambda x: x[0])
            self.action = (pose.copy(), command, duration, mode); self.last_mode = mode
            if command[0]:
                self.moves += 1; self.reverse_moves += int(command[0] < 0)
            elif mode == 'startup_peek': self.peeks += 1
            self.blocked_since = None; self.status = mode
            return np.asarray(command)
        if self.blocked_since is None: self.blocked_since = frame.time_s
        self.status = 'startup_near_field_unobserved'
        if frame.time_s-self.blocked_since >= p['blindness_wait_s']:
            self.status = 'startup_unobservable_safe_stop'; self.terminal = True
        return np.zeros(2)

    def _travel(self, frame, pose, stopped):
        if self.target.confirmed(frame.time_s):
            goal = self.target.goal(); role = 'measured_target_approach'
            if np.linalg.norm(pose[:2]-goal[:2]) < .15 and stopped:
                self.stage = 3; self.status = 'target_alignment_handover'; return np.zeros(2)
        else:
            goal = self.planner.frontier(self.grid, pose); role = 'observed_frontier_exploration'
        if goal is None:
            self.status = 'no_observed_reachable_frontier'; return np.zeros(2)
        result = self.planner.route(self.checker, pose, goal)
        self.status = role if result is not None else 'observed_route_blocked'
        return np.zeros(2) if result is None else result

    def _align(self, frame, pose, stopped):
        if not self.target.confirmed(frame.time_s):
            self.arrival_frames = []; self.status = 'target_reobservation_required'; return np.zeros(2)
        goal = self.target.goal(); p = self.config['planner']
        distance = np.linalg.norm(pose[:2]-goal[:2]); angle = abs(wrap(goal[2]-pose[2]))
        centered = abs(self.target.mask_center-.5) <= self.config['docking']['visual_center_tolerance_fraction']
        if distance <= p['goal_position_tolerance_m'] and angle <= p['goal_yaw_tolerance_rad'] and centered:
            if stopped and self.target.fix['sequence'] != self.last_arrival_target_sequence:
                self.arrival_frames.append(frame.time_s); self.last_arrival_target_sequence = self.target.fix['sequence']
            d = self.config['docking']
            if len(self.arrival_frames) >= d['stationary_confirmations'] and self.arrival_frames[-1]-self.arrival_frames[0] >= d['stationary_span_s']:
                self.status = 'arrived_rgbd_confirmed'; self.terminal = True
            else: self.status = 'arrival_stop_and_verify'
            return np.zeros(2)
        self.arrival_frames = []
        result = self.planner.route(self.checker, pose, goal)
        self.status = 'target_position_and_yaw_alignment' if result is not None else 'docking_route_blocked'
        return np.zeros(2) if result is None else result

    def step(self, frame, applied_vw=(0., 0.)):
        applied = np.asarray(applied_vw, float)
        if applied.shape != (2,) or not np.isfinite(applied).all(): raise ValueError('Invalid receiver actuator state')
        frame.validate(self.config); tracking = self.odometry.step(frame)
        if self.started is None: self.started = frame.time_s
        command = np.zeros(2); stopped = False
        if self.terminal:
            pass
        elif not tracking.tracked:
            self.status = tracking.reason; self.action = None
            if tracking.reason == 'rgbd_reference_lost_requires_reset': self.terminal = True
        else:
            pose = tracking.pose
            if self.previous_pose is not None:
                dt = frame.time_s-self.previous_time; delta = np.linalg.norm(pose[:2]-self.previous_pose[:2])
                dyaw = abs(wrap(pose[2]-self.previous_pose[2])); self.total_translation += delta
                if applied[0] < 0: self.reverse_distance += delta
                if self.last_mode == 'startup_peek': self.peek_rotation += dyaw
                s = self.config['startup']
                stopped = delta/dt <= s['stopped_linear_m_s'] and dyaw/dt <= s['stopped_yaw_rad_s']
            else: stopped = np.max(abs(applied)) < 1e-6
            stopped = bool(stopped and abs(applied[0]) <= .005 and abs(applied[1]) <= .02)
            self.previous_pose = pose.copy(); self.previous_time = frame.time_s
            self.grid.integrate(frame, pose); self.coverage.update(frame, pose, stopped)
            if self.detector is not None and frame.time_s-self.last_detection_s >= self.config['perception']['period_s']-1e-8:
                detections = self.detector.detect(frame, self.category)
                self.target.update(frame, pose, detections); self.last_detection_s = frame.time_s
            if self.stage == 1: command = self._startup(frame, pose, applied, stopped)
            elif self.stage == 2: command = self._travel(frame, pose, stopped)
            else: command = self._align(frame, pose, stopped)
            # All stages share the identical native lease + every early braking branch check.
            if command[0] < 0 and self.stage != 1:
                raise RuntimeError('Reverse command outside startup')
            if np.max(abs(command)) > 0 and not self._lease_safe(pose, applied, command):
                command = np.zeros(2); self.status = 'leased_body_sweep_not_certified'
        return dict(method_revision='rgbd-v1', epoch=self.epoch, observation_time_s=frame.time_s,
            valid_for_s=self.config['execution']['command_lease_s'], command_vw=command.tolist(),
            stage=self.stage, status=self.status, terminal=self.terminal,
            tracking=dict(tracked=tracking.tracked, reason=tracking.reason, inliers=tracking.inliers,
                          depth_residual_m=tracking.depth_residual_m),
            estimated_pose_se2=tracking.pose.tolist(), panorama_fraction=self.coverage.fraction,
            map=self.grid.stats, lidar_used=False, oracle_used=False,
            semantic_detector_enabled=self.detector is not None,
            target_confirmed=self.target.confirmed(frame.time_s))
