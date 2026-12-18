"""Bounded observation/replanning around the frozen staged parking tracker.

The scoring reference always remains station zero. Alternate stopped poses
are confined to a fixed 2 cm disk inside the unchanged online 2.5 cm bound.
"""
import copy
import numpy as np
from .staged_parking import ParkingPlanner, StagedParkingMPC, ParkingStage, primitive
from .relative_pose import wrap


class OffsetChecker:
    def __init__(self, checker, target):
        self.checker, self.target = checker, np.asarray(target)

    def batch_poses(self, poses):
        return self.checker.batch_poses(np.asarray(poses)+self.target)


def target_plan(pose, target, checker):
    """Rigid translation of planning coordinates, including every safety query."""
    target = np.asarray(target, float)
    if target.shape != (3,) or target[2] != 0. or np.linalg.norm(target[:2]) > .020000001:
        raise ValueError('Stopping target must remain inside the fixed 2 cm disk')
    stages, info = ParkingPlanner().plan(np.asarray(pose)-target,
        None if checker is None else OffsetChecker(checker, target))
    if not stages:
        return [], info
    stages = [ParkingStage(s.kind, s.gear, s.poses+target, s.controls.copy()) for s in stages]
    info = copy.deepcopy(info)
    info['target_in_station_frame'] = target.tolist()
    info['scoring_reference_in_station_frame'] = [0., 0., 0.]
    info['unchanged_online_position_m'] = .025
    info['unchanged_scoring_position_m'] = .03
    info['path'] = (np.asarray(info['path'])+target).tolist()
    for description, stage in zip(info['stages'], stages):
        description['start'], description['end'] = stage.poses[0].tolist(), stage.poses[-1].tolist()
    return stages, info


def tracker_for(stages, info, stamp):
    tracker = StagedParkingMPC()
    tracker.stages, tracker.plan_info, tracker.stage_start = stages, info, stamp
    return tracker


class RecoverableParkingMPC:
    # The order is declared before trials; all entries lie in the same disk.
    targets = np.array([[0., 0., 0.], [-.02, 0., 0.], [0., -.02, 0.],
        [0., .02, 0.], [.02, 0., 0.],
        [-.0141421356, -.0141421356, 0.], [-.0141421356, .0141421356, 0.],
        [.0141421356, -.0141421356, 0.], [.0141421356, .0141421356, 0.]])

    def __init__(self):
        self.tracker = StagedParkingMPC()
        self.mode = 'nominal'
        self.recovery_attempts = 0
        self.observation_steps = 0
        self.blocked_since = None
        self.repair_pending = False
        self.failed = None
        self.started = None
        self.travel = 0.
        self.last_pose = None
        self.last_gear = 0
        self.gear_changes = 0
        self.pending_plan = None
        self.events = []

    def _select(self, pose, checker, stamp):
        if self.recovery_attempts >= 3:
            self.failed = 'bounded_parking_recovery_exhausted'
            return False
        self.recovery_attempts += 1
        admitted = np.ones(len(self.targets), bool) if checker is None else checker.batch_poses(self.targets)
        # Prefer the original point. When it is obstructed, try the declared
        # stopping set; every full route must still pass the same native checker.
        for target in self.targets[admitted]:
            stages, info = target_plan(pose, target, checker)
            if not stages:
                continue
            drive_gears = [s.gear for s in stages if s.gear]
            changes = sum(a != b for a, b in zip(drive_gears, drive_gears[1:]))
            if self.last_gear and drive_gears and self.last_gear != drive_gears[0]:
                changes += 1
            if self.gear_changes+changes > 2:
                continue
            info['original_goal_admitted'] = bool(admitted[0])
            info['admitted_stopping_targets'] = self.targets[admitted].tolist()
            self.tracker = tracker_for(stages, info, stamp)
            self.mode, self.pending_plan = 'checked_stopping_set_path', info
            self.events.append(dict(time_s=stamp, event='checked_recovery_path',
                                    target=target.tolist(), planned_reversals=changes))
            return True
        # A short, fully stopped observation primitive can change the scan
        # viewpoint. No unverified continuation beyond its endpoint is assumed.
        if self.observation_steps < 3 and (checker is None or checker.batch_poses([pose])[0]):
            options = []
            for kind, amount in [('turn', -.12), ('turn', .12),
                                 ('drive', .035), ('drive', -.035)]:
                stage = primitive(pose, kind, amount)
                if np.max(abs(stage.poses[:, 2])) > .8:
                    continue
                if stage.gear and self.last_gear and stage.gear != self.last_gear and self.gear_changes >= 2:
                    continue
                if checker is not None and not checker.batch_poses(stage.poses).all():
                    continue
                end = stage.poses[-1]
                if np.linalg.norm(end[:2]) > np.linalg.norm(pose[:2])+.04:
                    continue
                probes = np.tile(end, (9, 1)); probes[:, 2] = np.linspace(-.6, .6, 9)
                freedom = 9 if checker is None else int(checker.batch_poses(probes).sum())
                score = np.linalg.norm(end[:2])+.05*abs(end[2])-.004*freedom
                options.append((score, stage))
            if options:
                _, stage = min(options, key=lambda item: item[0])
                self.observation_steps += 1
                info = dict(reason='checked_observation_prefix', planned_reversals=0,
                    planned_duration_s=stage.duration, planned_path_m=float(abs(stage.controls[:, 0]).sum()/30),
                    target_in_station_frame=stage.poses[-1].tolist(),
                    scoring_reference_in_station_frame=[0., 0., 0.],
                    path=stage.poses[::3].tolist(),
                    stages=[dict(kind=stage.kind, gear=stage.gear, duration_s=stage.duration,
                        start=stage.poses[0].tolist(), end=stage.poses[-1].tolist())])
                self.tracker = tracker_for([stage], info, stamp)
                self.mode, self.pending_plan = 'checked_observation_prefix', info
                self.events.append(dict(time_s=stamp, event=self.mode))
                return True
        self.failed = 'no_checked_recovery_path_or_observation'
        return False

    def command(self, pose, previous, stamp, checker=None):
        pose, previous = np.asarray(pose, float), np.asarray(previous, float)
        if self.started is None:
            self.started = stamp
        if self.last_pose is not None:
            self.travel += float(np.linalg.norm(pose[:2]-self.last_pose[:2]))
        self.last_pose = pose.copy()
        if self.mode != 'nominal' and (stamp-self.started > 22. or self.travel > .8):
            self.failed = 'bounded_parking_recovery_budget'
        if self.failed:
            return np.zeros(2), dict(reason=self.failed, failed=True,
                                     recovery_events=self.events)
        if self.repair_pending:
            if abs(previous[0]) >= .008 or abs(previous[1]) >= .035:
                return np.zeros(2), dict(reason='stop_before_recovery_replan', recovery_mode=self.mode)
            self.repair_pending = False
            self.blocked_since = None
            if not self._select(pose, checker, stamp):
                return np.zeros(2), dict(reason=self.failed, failed=True, recovery_events=self.events)
        command, info = self.tracker.command(pose, previous, stamp, checker)
        # A nominal point-route rejection is not a terminal trial failure.
        # First stop, acquire the current scan, and search the bounded branch.
        if info.get('failed') or self.tracker.complete:
            self.repair_pending = True
            info = dict(reason='recovery_replan_requested', previous_reason=info['reason'])
            command = np.zeros(2)
        elif info['reason'] == 'tracking_horizon_blocked':
            if self.blocked_since is None:
                self.blocked_since = stamp
            if stamp-self.blocked_since >= .4-1e-8:
                self.repair_pending = True
        else:
            self.blocked_since = None
        gear = int(np.sign(command[0])) if abs(command[0]) > .01 else 0
        if gear and self.last_gear and gear != self.last_gear:
            if self.gear_changes >= 2:
                self.failed = 'parking_gear_budget_exhausted'
                return np.zeros(2), dict(reason=self.failed, failed=True)
            self.gear_changes += 1
        if gear:
            self.last_gear = gear
        info.update(recovery_mode=self.mode, recovery_attempts=self.recovery_attempts,
                    observation_steps=self.observation_steps, committed_gear_changes=self.gear_changes)
        if self.pending_plan is not None:
            info['parking_plan'] = self.pending_plan
            self.pending_plan = None
        return command, info
