import numpy as np
import pytest
from rgbnav.curvature_map import advance
from rgbnav.staged_parking import StagedParkingMPC
from rgbnav.recoverable_parking import RecoverableParkingMPC, target_plan


def test_nominal_safe_case_keeps_frozen_stage_commands():
    old, new = StagedParkingMPC(), RecoverableParkingMPC()
    pose, applied = np.array([.14, .08, -.17]), np.zeros(2)
    for frame in range(70):
        a, _ = old.command(pose, applied, frame*.1)
        b, info = new.command(pose, applied, frame*.1)
        np.testing.assert_array_equal(a, b)
        assert new.recovery_attempts == 0
        for _ in range(3):
            applied += np.clip(b-applied, [-.02, -.05], [.02, .05])
            pose = advance(pose, applied, 1/30)
        if np.linalg.norm(pose[:2]) < .025 and abs(pose[2]) < .045:
            break


def test_blocked_reference_uses_checked_original_tolerance_without_false_arrival():
    class BlockedPoint:
        def batch_poses(self, poses):
            return np.linalg.norm(np.asarray(poses)[:, :2], axis=1) > .012
    checker = BlockedPoint()
    control = RecoverableParkingMPC()
    pose, applied = np.array([.14, .08, -.17]), np.zeros(2)
    plans = []
    for frame in range(120):
        cmd, info = control.command(pose, applied, frame*.1, checker)
        assert not info.get('failed')
        if 'parking_plan' in info:
            plans.append(info['parking_plan'])
        dense, _ = control.tracker.rollout(pose, applied, np.tile(cmd, (2, 1)), brake=True)
        assert checker.batch_poses(dense).all()
        for _ in range(3):
            applied += np.clip(cmd-applied, [-.02, -.05], [.02, .05])
            pose = advance(pose, applied, 1/30)
        if np.linalg.norm(pose[:2]) < .025 and abs(pose[2]) < .045:
            break
    assert frame*.1 < 10.
    assert .012 < np.linalg.norm(pose[:2]) < .025
    assert plans and plans[-1]['scoring_reference_in_station_frame'] == [0., 0., 0.]
    assert plans[-1]['target_in_station_frame'] == [-.02, 0., 0.]
    assert control.recovery_attempts == 1


def test_observation_prefix_does_not_need_an_admitted_final_goal_and_is_bounded():
    class NoStoppingGoal:
        def batch_poses(self, poses):
            return np.linalg.norm(np.asarray(poses)[:, :2], axis=1) > .04
    checker = NoStoppingGoal()
    control = RecoverableParkingMPC()
    pose, applied, observed = np.array([.14, .08, -.17]), np.zeros(2), False
    for frame in range(150):
        cmd, info = control.command(pose, applied, frame*.1, checker)
        observed |= info.get('recovery_mode') == 'checked_observation_prefix'
        for _ in range(3):
            applied += np.clip(cmd-applied, [-.02, -.05], [.02, .05])
            pose = advance(pose, applied, 1/30)
        assert checker.batch_poses([pose])[0]
        if info.get('failed'):
            break
    assert observed and info.get('failed')
    assert control.observation_steps <= 3 and control.recovery_attempts <= 3
    assert frame*.1 < 15.


def test_recovery_never_relaxes_an_unsafe_current_footprint():
    class BlockAll:
        def batch_poses(self, poses):
            return np.zeros(len(poses), bool)
    control = RecoverableParkingMPC()
    for frame in range(2):
        cmd, info = control.command(np.array([.14, .08, -.17]), np.zeros(2), frame*.1, BlockAll())
        np.testing.assert_array_equal(cmd, [0., 0.])
    assert info.get('failed')


def test_stopping_targets_and_safety_queries_stay_in_declared_disk():
    assert np.max(np.linalg.norm(RecoverableParkingMPC.targets[:, :2], axis=1)) <= .020000001
    for bad in [[-.021, 0., 0.], [0., 0., .01]]:
        with pytest.raises(ValueError, match='2 cm'):
            target_plan([.1, .05, 0.], bad, None)
    class Recorder:
        def __init__(self):
            self.queries = []
        def batch_poses(self, poses):
            self.queries.append(np.asarray(poses))
            return np.ones(len(poses), bool)
    checker = Recorder()
    stages, _ = target_plan([.14, .08, -.17], [-.02, 0., 0.], checker)
    np.testing.assert_allclose(stages[0].poses[0], [.14, .08, -.17])
    np.testing.assert_allclose(stages[-1].poses[-1], [-.02, 0., 0.], atol=1e-12)
    np.testing.assert_allclose(checker.queries[0][0], [.14, .08, -.17])
    np.testing.assert_allclose(checker.queries[0][1], [-.02, 0., 0.])
