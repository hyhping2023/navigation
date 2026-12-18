import numpy as np
import pytest
from rgbnav.curvature_map import advance
from rgbnav.staged_parking import ParkingPlanner, StagedParkingMPC, stopped_profile
from rgbnav.parking_metrics import motion_metrics


@pytest.mark.parametrize('distance,limit,increment', [(.16, .08, .02), (.73, .5, .05),
                                                      (.001, .08, .02)])
def test_stopped_profile_has_exact_displacement_and_receivable_acceleration(distance, limit, increment):
    profile = stopped_profile(distance, limit, increment)
    assert profile.sum()/30 == pytest.approx(distance)
    assert (profile >= 0).all() and profile.max() <= limit
    assert abs(np.diff(np.r_[0., profile])).max() <= increment+1e-12
    assert profile[-1] == 0.


def test_direct_path_reaches_taught_pose_without_repeated_reversals():
    stages, info = ParkingPlanner().plan([.14, .08, -.17])
    assert stages and info['planned_reversals'] == 0
    assert info['planned_duration_s'] < 7.
    np.testing.assert_allclose(stages[-1].poses[-1], 0., atol=1e-12)
    assert {s.gear for s in stages if s.kind == 'drive'} == {-1}
    for stage in stages:
        np.testing.assert_equal(stage.controls[-1], [0., 0.])


def test_cusp_is_committed_and_crossed_only_after_stopping():
    controller = StagedParkingMPC()
    pose, applied, gears, switches = np.array([-.01, .08, .0]), np.zeros(2), [], []
    last_stage = None
    for frame in range(160):
        command, info = controller.command(pose, applied, frame*.1)
        if controller.stage_index != last_stage:
            switches.append(applied.copy())
            last_stage = controller.stage_index
        if abs(command[0]) > .01:
            gears.append(np.sign(command[0]))
        for _ in range(3):
            applied += np.clip(command-applied, [-.02, -.05], [.02, .05])
            pose = advance(pose, applied, 1/30)
        if controller.complete or controller.failed:
            break
    assert controller.complete and not controller.failed
    assert np.linalg.norm(pose[:2]) < .015 and abs(pose[2]) < .04
    assert sum(a != b for a, b in zip(gears, gears[1:])) == 1
    assert np.max(abs(np.array(switches)), axis=0)[0] < .008
    assert np.max(abs(np.array(switches)), axis=0)[1] < .035
    command, _ = controller.command(pose, applied, 20.)
    np.testing.assert_equal(command, [0., 0.])


def test_closed_loop_reaches_online_parking_tolerance_quickly_with_fixed_gear():
    controller = StagedParkingMPC()
    pose, applied, signs = np.array([.139, .076, -.167]), np.zeros(2), []
    for frame in range(100):
        if np.linalg.norm(pose[:2]) < .025 and abs(pose[2]) < .045:
            break
        command, info = controller.command(pose, applied, frame*.1)
        assert not controller.failed
        if abs(command[0]) > .01:
            signs.append(np.sign(command[0]))
        for _ in range(3):
            applied += np.clip(command-applied, [-.02, -.05], [.02, .05])
            pose = advance(pose, applied, 1/30)
    assert frame*.1 < 8.
    assert np.linalg.norm(pose[:2]) < .025 and abs(pose[2]) < .045
    assert set(signs) == {-1}


def test_map_rejection_stops_without_an_unchecked_escape():
    class BlockedGoal:
        def batch_poses(self, poses):
            return np.linalg.norm(np.asarray(poses)[:, :2], axis=1) > .02
    controller = StagedParkingMPC()
    command, info = controller.command(np.array([.14, .08, -.17]), np.zeros(2), 0., BlockedGoal())
    np.testing.assert_equal(command, [0., 0.])
    assert info['failed'] and info['reason'] == 'no_checked_parking_path'


def test_new_obstacle_blocks_tracking_and_does_not_select_opposite_gear():
    class Gate:
        blocked = False
        def batch_poses(self, poses):
            return np.full(len(poses), not self.blocked)
    gate = Gate(); controller = StagedParkingMPC()
    pose, previous = np.array([.14, .08, -.17]), np.zeros(2)
    controller.command(pose, previous, 0., gate)
    stages = controller.stages
    gate.blocked = True
    command, info = controller.command(pose, previous, .1, gate)
    np.testing.assert_equal(command, [0., 0.])
    assert info['reason'] == 'tracking_horizon_blocked'
    assert controller.stages is stages


def test_motion_metrics_ignore_stops_and_short_direction_noise():
    states = np.zeros((5, 21)); states[:, 1] = np.arange(5)*.1
    states[:, 2] = [0., .01, .02, .01, 0.]; states[:, 5] = 1.
    values = [.05]*3+[0.]*2+[-.05]*3+[.05]+[0.]*2
    observations = [dict(time_s=i*.1, policy_prediction=dict(command_vw=[v, 0.]))
                    for i, v in enumerate(values)]
    metrics = motion_metrics(states, observations)
    assert metrics['direction_changes'] == 1
    assert metrics['path_length_m'] == pytest.approx(.04)
    assert metrics['forward_distance_m'] == pytest.approx(.02)
    assert metrics['reverse_distance_m'] == pytest.approx(.02)
