"""Observed-free rotation/forward recovery; no map edits or backwards travel."""
from pathlib import Path
import numpy as np
from rgbnav.contracts import load_config
from rgbnav.online_map import OnlineMap
from rgbnav.curvature_map import ArcChecker, advance
from rgbnav.depth_safety import reachable_prefix
from rgbnav.clearance_recovery import ClearanceRecovery, RecoveryChecker


def fixture():
    config = load_config(Path(__file__).parents[1]/'config/method_r16_final.json')
    grid = OnlineMap(config)
    grid.seen.fill(1.)
    grid.log_odds.fill(-2.)
    grid.log_odds[tuple(grid.cells([.31, .31]))] = 3.
    grid._distance = None
    return config, grid


def test_escape_preserves_map_and_ends_inside_normal_padding():
    config, grid = fixture()
    original = grid.log_odds.copy(), grid.seen.copy()
    recovery = ClearanceRecovery(config)
    assert recovery.plan(grid, np.zeros(3), 0.)
    assert ArcChecker(grid).pose(recovery.goal[:2], recovery.goal[2])[0]
    assert recovery.last_info['maximum_forward_distance_m'] <= .35
    assert np.array_equal(original[0], grid.log_odds) and np.array_equal(original[1], grid.seen)


def test_unknown_start_cannot_use_recovery_to_bypass_visibility():
    config, grid = fixture()
    grid.seen.fill(0.)
    recovery = ClearanceRecovery(config)
    assert not recovery.plan(grid, np.zeros(3), 0.)


def test_escape_trajectory_and_braking_remain_known_free():
    config, grid = fixture()
    recovery = ClearanceRecovery(config)
    pose, velocity = np.zeros(3), np.zeros(2)
    assert recovery.plan(grid, pose, 0.)
    for k in range(100):
        command, reason = recovery.command(grid, pose, k*.1)
        assert command[0] >= 0.
        checker = RecoveryChecker(grid)
        checker.margin = recovery.margin
        assert reachable_prefix(checker, pose, velocity, command, .9)
        following = velocity+np.clip(command-velocity, -np.array([.6, 1.5])*.1, np.array([.6, 1.5])*.1)
        pose = advance(pose, (velocity+following)*.5, .1)
        velocity = following
        if not recovery.active and max(abs(velocity)) < .001:
            break
    assert recovery.stage == 'completed' and k < 90
    assert ArcChecker(grid).pose(pose[:2], pose[2])[0]


def test_recovery_has_time_and_episode_attempt_limits():
    config, grid = fixture()
    recovery = ClearanceRecovery(config)
    assert recovery.plan(grid, np.zeros(3), 0.)
    command, reason = recovery.command(grid, np.zeros(3), 9.1)
    assert not command.any() and reason == 'clearance_recovery_timeout'
    recovery.attempts = 2
    assert not recovery.plan(grid, np.zeros(3), 10.)


def test_fresh_obstacle_blocks_the_recovery_braking_prefix():
    config, grid = fixture()
    recovery = ClearanceRecovery(config)
    assert recovery.plan(grid, np.zeros(3), 0.)
    grid.log_odds[tuple(grid.cells([.1, 0.]))] = 3.
    grid._distance = None
    checker = RecoveryChecker(grid)
    checker.margin = recovery.margin
    assert not reachable_prefix(checker, np.zeros(3), np.zeros(2), [.12, 0.], .9)
