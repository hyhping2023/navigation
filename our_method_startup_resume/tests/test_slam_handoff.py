import json
from pathlib import Path
import numpy as np
import pytest
from rgbnav.relative_pose import matrix
from rgbnav.curvature_map import ArcChecker, advance
from rgbnav.lidar_map import LidarMap
from rgbnav.slam_handoff import restore_grid, HandoffSafety, footprint_diagnosis, StationFrameChecker
from rgbnav.feasible_terminal import FeasibleTerminalMPC

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT/'outputs/relative_pose_servo_mpc_20261026_v1/config.json').read_text())
DIAGNOSIS = ROOT/'outputs/slam_handoff_diagnosis_20261026_v2'


def test_mpc_warm_start_advances_one_observation_not_one_knot():
    mpc = FeasibleTerminalMPC()
    mpc.plan = np.c_[np.arange(10)/100, np.arange(10)/20]
    shifted = mpc.warm_start(.1)
    np.testing.assert_allclose(shifted[:-1], mpc.plan[:-1]*5/6+mpc.plan[1:]/6)
    np.testing.assert_allclose(shifted[-1], mpc.plan[-1]*5/6)
    np.testing.assert_allclose(mpc.warm_start(.6)[:-1], mpc.plan[1:])


def test_dense_mpc_prediction_matches_receiver_ramp_and_brakes():
    mpc = FeasibleTerminalMPC()
    rng = np.random.default_rng(2)
    plan = rng.uniform([-0.1, -.6], [.1, .6], (10, 2))
    start, velocity = np.array([.1, -.08, .2]), np.array([.02, -.1])
    poses, controls = mpc.rollout_dense(start, velocity, plan, brake=True)
    q, v = start.copy(), velocity.copy()
    for i, request in enumerate(np.repeat(plan, 18, axis=0)):
        v += np.clip(request-v, [-.02, -.05], [.02, .05])
        q = advance(q, v, 1/30)
        np.testing.assert_allclose(poses[i], q, atol=1e-12)
        np.testing.assert_allclose(controls[i], v, atol=1e-12)
    np.testing.assert_allclose(controls[-1], 0., atol=1e-12)


def test_map_handoff_restores_missing_microwave_ray_query_without_clearing():
    arrays = dict(np.load(DIAGNOSIS/'handoff_2.npz'))
    grid = restore_grid(CONFIG, arrays)
    base = arrays['handoff_map_from_base']
    pose = np.r_[base[:2, 3], np.arctan2(base[1, 0], base[0, 0])]
    raw_log_odds = grid.log_odds.copy()
    passed = footprint_diagnosis(grid, pose)
    assert passed['passed'] and passed['raw_occupied_padded_cells'] > 0
    assert passed['reason'] == 'current_and_independent_C1_polygon_free'
    grid.ray_refinement.current = None
    grid.ray_refinement.history = []
    assert not footprint_diagnosis(grid, pose)['passed']
    np.testing.assert_equal(raw_log_odds, grid.log_odds)
    assert passed['margin_m'] == pytest.approx(.07375)


def test_station_map_transform_is_from_estimates_of_same_base():
    arrays = dict(np.load(DIAGNOSIS/'handoff_0.npz'))
    safety = HandoffSafety(CONFIG, arrays)
    station_pose = np.array([-.08, .02, -.1])
    safety.attach(station_pose)
    np.testing.assert_allclose(safety.map_from_station@matrix(station_pose), arrays['handoff_map_from_base'], atol=1e-12)
    checker = safety.checker()
    assert checker.batch_poses([station_pose])[0] == ArcChecker(safety.grid).batch_poses(
        checker.map_poses([station_pose]))[0]
    with pytest.raises(ValueError, match='locked'):
        safety.attach(station_pose)


def test_handoff_rejects_oracle_fields_and_noncausal_history():
    arrays = dict(np.load(DIAGNOSIS/'handoff_0.npz'))
    with pytest.raises(ValueError, match='fields'):
        restore_grid(CONFIG, dict(arrays, world_pose=np.zeros(3)))
    arrays['handoff_history_times'] = arrays['handoff_history_times'][::-1]
    with pytest.raises(ValueError, match='Noncausal'):
        restore_grid(CONFIG, arrays)


def test_obstacle_residual_increases_when_footprint_approaches_wall():
    grid = LidarMap(CONFIG)
    grid.seen[:] = 1.
    wall = grid.cells([[.7, 0.]])[0, 0]
    grid.log_odds[wall:wall+2, :] = 2.
    checker = StationFrameChecker(grid, np.eye(4))
    far = checker.obstacle_residual([[0., 0., 0.]])
    near = checker.obstacle_residual([[.5, 0., 0.]])
    assert np.sum(near**2) > np.sum(far**2)+1.


def test_new_mpc_converges_in_free_space():
    mpc = FeasibleTerminalMPC()
    start = np.array([-.10, .09, -.15])
    _, info = mpc.command(start, np.zeros(2), 0.)
    poses, controls = mpc.rollout_dense(start, np.zeros(2), mpc.plan)
    assert np.linalg.norm(poses[-1, :2]) < .03
    assert abs(poses[-1, 2]) < .06
    assert (abs(controls) <= [.100001, .600001]).all()


def test_mpc_keeps_verified_stopping_prefix_when_goal_is_unreachable():
    class Wall:
        def batch_poses(self, poses):
            return np.asarray(poses)[:, 0] <= -.05
        def obstacle_residual(self, poses):
            return np.maximum(0., np.asarray(poses)[:, 0]+.05)/.02
    mpc = FeasibleTerminalMPC()
    start = np.array([-.15, 0., 0.])
    command, info = mpc.command(start, np.zeros(2), 0., Wall())
    assert info['reason'] == 'obstacle_aware_terminal_mpc'
    assert command[0] > 0.
    poses, controls = mpc.rollout_dense(start, np.zeros(2), mpc.plan, brake=True)
    assert Wall().batch_poses(poses).all()
    np.testing.assert_allclose(controls[-1], 0., atol=1e-12)
