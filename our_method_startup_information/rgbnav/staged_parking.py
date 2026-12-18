"""Committed, bounded-gear parking paths with time-referenced MPC tracking.

All coordinates belong to the scan-registered taught-station frame. The
planner receives exactly the same map checker as the previous terminal MPC.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import least_squares
from .relative_pose import wrap
from .curvature_map import advance


@dataclass
class ParkingStage:
    kind: str
    gear: int
    poses: np.ndarray
    controls: np.ndarray

    @property
    def duration(self):
        return len(self.controls)/30


def stopped_profile(distance, limit, increment):
    """Exact-area 30 Hz profile, with the receiver's acceleration and a stop."""
    distance = abs(float(distance))
    if distance < 1e-9:
        return np.zeros(1)
    count = max(2, int(np.ceil(distance/limit*30))+1)
    while True:
        index = np.arange(count)
        profile = np.minimum(limit, np.minimum((index+1)*increment,
                                              (count-1-index)*increment))
        area = profile.sum()/30
        if area >= distance:
            return profile*(distance/area)
        count += 1


def primitive(start, kind, amount):
    channel = 0 if kind == 'drive' else 1
    profile = stopped_profile(amount, .08 if channel == 0 else .50,
                              .02 if channel == 0 else .05)*np.sign(amount)
    controls = np.zeros((len(profile), 2))
    controls[:, channel] = profile
    pose, poses = np.asarray(start, float).copy(), [np.asarray(start, float).copy()]
    for control in controls:
        pose = advance(pose, control, 1/30)
        poses.append(pose)
    return ParkingStage(kind, int(np.sign(amount)) if channel == 0 else 0,
                        np.asarray(poses), controls)


class ParkingPlanner:
    """Enumerate zero/one-cusp paths; rank reversals, time and length explicitly."""
    def plan(self, start, checker=None):
        began = time.perf_counter()
        start = np.asarray(start, float)
        if checker is not None and not checker.batch_poses([start, np.zeros(3)]).all():
            return [], dict(reason='no_checked_parking_path', checked_candidates=0,
                start_and_goal_admitted=False, planning_wall_s=time.perf_counter()-began)
        displacement = -start[:2]
        length = float(np.linalg.norm(displacement))
        proposals = []

        def proposal(strokes):
            q, stages = start.copy(), []
            for heading, signed_length in strokes:
                delta = float(wrap(heading-q[2]))
                if abs(delta) > 1e-6:
                    stage = primitive(q, 'turn', delta)
                    stages.append(stage); q = stage.poses[-1]
                if abs(signed_length) > 1e-6:
                    stage = primitive(q, 'drive', signed_length)
                    stages.append(stage); q = stage.poses[-1]
            if abs(q[2]) > 1e-6:
                stages.append(primitive(q, 'turn', -q[2]))
            gears = [s.gear for s in stages if s.gear]
            reversals = sum(a != b for a, b in zip(gears, gears[1:]))
            duration = sum(s.duration for s in stages)
            travel = sum(abs(distance) for _, distance in strokes)
            # A reversal costs two seconds in addition to its actual stopped
            # motion profile. All planned endpoints still equal the taught pose.
            score = duration+2*reversals+travel
            if stages and duration <= 15. and travel <= .65:
                proposals.append((score, stages, reversals, travel))

        if length < 1e-6:
            proposal([])
        else:
            bearing = np.arctan2(displacement[1], displacement[0])
            for gear in [1, -1]:
                heading = float(wrap(bearing+(np.pi if gear < 0 else 0.)))
                if abs(heading) <= .78:
                    proposal([(heading, gear*length)])
            headings = np.unique(np.r_[np.linspace(-.75, .75, 11), 0.,
                                       np.clip(start[2], -.75, .75)])
            for gear in [1, -1]:
                for first in headings:
                    for second in headings:
                        basis = np.array([[gear*np.cos(first), -gear*np.cos(second)],
                                          [gear*np.sin(first), -gear*np.sin(second)]])
                        if abs(np.linalg.det(basis)) < .03:
                            continue
                        distances = np.linalg.solve(basis, displacement)
                        if np.min(distances) < .015 or distances.sum() > .65:
                            continue
                        proposal([(first, gear*distances[0]),
                                  (second, -gear*distances[1])])
        checked = 0
        for score, stages, reversals, travel in sorted(proposals, key=lambda p: p[0]):
            poses = np.concatenate([s.poses for s in stages])
            if np.max(abs(poses[:, 2])) > .80 or np.max(np.linalg.norm(poses[:, :2], axis=1)) > .75:
                continue
            checked += 1
            # Every stage starts/ends stopped and its reference respects the
            # exact acceleration ramp. Every reference pose is checked at 30 Hz.
            if checker is not None and not checker.batch_poses(poses).all():
                continue
            return stages, dict(reason='committed_parking_path',
                planned_reversals=reversals, planned_path_m=float(travel),
                planned_duration_s=sum(s.duration for s in stages),
                score=float(score), checked_candidates=checked,
                planning_wall_s=time.perf_counter()-began,
                stages=[dict(kind=s.kind, gear=s.gear, duration_s=s.duration,
                             start=s.poses[0].tolist(), end=s.poses[-1].tolist()) for s in stages],
                path=poses[::3].tolist(), target_in_station_frame=[0., 0., 0.])
        return [], dict(reason='no_checked_parking_path', checked_candidates=checked,
                        planning_wall_s=time.perf_counter()-began)


class StagedParkingMPC:
    """Track a fixed stage and stop at every boundary before changing gear."""
    horizon = 8

    def __init__(self):
        self.stages = None
        self.stage_index = 0
        self.stage_start = None
        self.plan_info = None
        self.previous_plan = None
        self.failed = None
        self.complete = False

    @staticmethod
    def rollout(pose, previous, plan, brake=False):
        velocity = np.asarray(previous, float).copy()
        blocks = []
        for requested in plan:
            block = velocity+np.clip(requested-velocity,
                -np.arange(1, 4)[:, None]*[.02, .05],
                np.arange(1, 4)[:, None]*[.02, .05])
            blocks.append(block); velocity = block[-1]
        if brake:
            count = max(1, int(np.ceil(max(abs(velocity)/[.02, .05]))))
            ramp = np.arange(1, count+1)[:, None]*[.02, .05]
            blocks.append(velocity+np.clip(-velocity, -ramp, ramp))
        controls = np.concatenate(blocks)
        turn = controls[:, 1]/30
        heading = pose[2]+np.cumsum(turn)
        length = controls[:, 0]/30*np.sinc(turn/(2*np.pi))
        poses = np.column_stack((pose[0]+np.cumsum(length*np.cos(heading-turn/2)),
            pose[1]+np.cumsum(length*np.sin(heading-turn/2)), wrap(heading)))
        return poses, controls

    def command(self, pose, previous, stamp, checker=None):
        pose, previous = np.asarray(pose, float), np.asarray(previous, float)
        if self.complete:
            return np.zeros(2), dict(reason='parking_path_complete', stage_index=self.stage_index)
        new_path = False
        if self.stages is None:
            self.stages, self.plan_info = ParkingPlanner().plan(pose, checker)
            self.stage_start = stamp
            new_path = True
            if not self.stages:
                self.failed = 'no_checked_parking_path'
        if self.failed:
            return np.zeros(2), dict(reason=self.failed, failed=True,
                                     parking_plan=self.plan_info)
        stage = self.stages[self.stage_index]
        elapsed = max(0., stamp-self.stage_start)
        delta = pose-stage.poses[-1]
        delta[2] = wrap(delta[2])
        reached = (np.linalg.norm(delta[:2]) < .012 and abs(delta[2]) < .035
                   and abs(previous[0]) < .008 and abs(previous[1]) < .035)
        if elapsed >= stage.duration-.1 and reached:
            self.stage_index += 1
            self.previous_plan = None
            if self.stage_index == len(self.stages):
                # Normally the unchanged service's tighter online arrival
                # predicate already requests a stop before the reference ends.
                self.complete = True
                return np.zeros(2), dict(reason='parking_path_complete',
                    stage_index=self.stage_index, parking_plan=self.plan_info)
            stage = self.stages[self.stage_index]
            self.stage_start, elapsed = stamp, 0.
        if elapsed > stage.duration+3.:
            self.failed = 'parking_stage_tracking_timeout'
            return np.zeros(2), dict(reason=self.failed, failed=True,
                stage_index=self.stage_index, endpoint_error=delta.tolist())
        # The reference advances with actual elapsed simulation time. Its
        # terminal pose remains fixed after the planned end of the stage.
        indices = np.clip(np.rint((elapsed+np.arange(1, self.horizon+1)*.1)*30).astype(int),
                          0, len(stage.controls))
        reference = stage.poses[indices]
        ref_controls = stage.controls[np.minimum(indices, len(stage.controls)-1)]
        turn_only = stage.kind == 'turn'
        if turn_only:
            lower, upper = np.full(self.horizon, -.6), np.full(self.horizon, .6)
            def unpack(flat):
                return np.column_stack((np.zeros(self.horizon), flat))
            seed = ref_controls[:, 1]
        else:
            lower = np.tile([0. if stage.gear > 0 else -.1, -.6], self.horizon)
            upper = np.tile([.1 if stage.gear > 0 else 0., .6], self.horizon)
            def unpack(flat):
                return flat.reshape(-1, 2)
            seed = ref_controls.ravel()
        def residual(flat):
            plan = unpack(flat)
            dense, _ = self.rollout(pose, previous, plan)
            difference = dense[2::3]-reference
            difference[:, 2] = wrap(difference[:, 2])
            normalized = difference/[.012, .012, .045]
            smooth = np.diff(np.vstack((previous, plan)), axis=0)/[.10, .6]
            return np.r_[normalized.ravel(), 1.5*normalized[-1],
                         .12*((plan-ref_controls)/[.08, .5]).ravel(), .06*smooth.ravel()]
        if self.previous_plan is not None:
            warm = np.vstack((self.previous_plan[1:], self.previous_plan[-1]))
            warm = warm[:, 1] if turn_only else warm.ravel()
            if np.sum(residual(warm)**2) < np.sum(residual(seed)**2):
                seed = warm
        seed = np.clip(seed, lower+1e-9, upper-1e-9)
        fit = least_squares(residual, seed, bounds=(lower, upper), max_nfev=12,
                            ftol=.01, xtol=.003, gtol=.01)
        plan = unpack(fit.x)
        dense, _ = self.rollout(pose, previous, plan, brake=True)
        info = dict(reason='committed_stage_tracking_mpc', stage_index=self.stage_index,
            stage_kind=stage.kind, stage_gear=stage.gear, stage_elapsed_s=elapsed,
            stage_duration_s=stage.duration, horizon_s=.8, path_replans=0,
            tracking_error=delta.tolist(), predicted_terminal_pose=dense[23].tolist(),
            planned_reversals=self.plan_info['planned_reversals'],
            full_plan_and_brake_sample_hz=30)
        if new_path:
            info['parking_plan'] = self.plan_info
        if checker is not None and not checker.batch_poses(dense).all():
            info['reason'] = 'tracking_horizon_blocked'
            return np.zeros(2), info
        self.previous_plan = plan.copy()
        return plan[0].copy(), info
