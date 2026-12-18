"""Reverse recovery must own its trail, lease, stage and finite budgets."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.curvature_map import advance
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_reverse import StartupReverse
from rgbnav.trajectory_follower import TrajectoryFollower
from test_practical_motion import free_grid, geometry


def config():
    return load_config(Path(__file__).parents[1] / 'config/method_r16_startup_reverse.json')


def approach(reverse):
    for x in np.linspace(0., .2, 21):
        reverse.record_forward(np.array([x, 0., 0.]), [.06, 0.])


def prepared():
    c = config(); g = free_grid(c); n = PracticalNavigator(c)
    r = n.startup_survey.reverse
    approach(r)
    n.startup_survey.egress_anchor = np.zeros(2)
    n.startup_survey.egress_distance = .2
    pose = np.array([.2, 0., 0.])
    assert r.begin(StartupEgressChecker(g, [0., 0.]), pose, 0., .4)
    n.startup_survey.stage = 'reverse_brake'
    return c, g, n, pose


def test_retreat_stops_reobserves_and_requires_new_panorama(monkeypatch):
    c, g, n, pose = prepared()
    monkeypatch.setattr(n, 'refresh_geometry', lambda *args: None)
    velocity = np.zeros(2); history = []
    obj = SimpleNamespace(confirmed=lambda t: False, pursuit=lambda t: None, center=None)
    for tick in range(45):
        t = tick / 10
        result = n.step(g, geometry(c, pose, t), obj, t)
        history.append(result)
        assert result['failure'] is None
        command = np.array(result['command_vw'])
        if command[0] < 0.:
            assert tick >= 3
            assert result['controller_state']['bounded_startup_reverse_authorized']
            assert result['controller_state']['final_command_gate']['passed']
            assert command[0] >= -.06 and command[1] == 0.
        for _ in range(3):
            velocity += np.clip(command - velocity, [-.02, -.05], [.02, .05])
            pose = advance(pose, velocity, 1 / 30)
        if result['reason'] == 'startup_reverse_fresh_scan_ready':
            break
    assert tick < 44
    assert .05 <= .2 - pose[0] <= .10
    assert np.max(abs(velocity)) <= .005
    assert n.startup_survey.reverse.observations >= 3
    assert n.startup_survey.stage == 'seek_viewpoint'
    assert not n.scan_complete and not n.startup_survey.panorama_completed
    assert n.covered.sum() == 0 and n.startup_survey.reverse.attempts == 1
    assert .29 <= n.startup_survey.egress_distance <= .30
    assert not n.startup_survey.reverse.active


@pytest.mark.parametrize('bad', ['no_trail', 'unknown_rear', 'occupied_rear', 'discontinuous',
                                 'attempts', 'total_reverse', 'total_egress', 'radius'])
def test_no_reverse_without_finite_executed_and_current_free_sweep(bad):
    c = config(); g = free_grid(c); r = StartupReverse(c); approach(r)
    pose = np.array([.2, 0., 0.]); remaining = .4
    if bad == 'no_trail': r.trail = []
    if bad == 'discontinuous': r.record_forward(np.array([.4, 0., 0.]), [.06, 0.]); pose[0] = .4
    if bad == 'unknown_rear': g.seen[tuple(g.cells([-.17, 0.]))] = 0.
    if bad == 'occupied_rear': g.log_odds[tuple(g.cells([-.17, 0.]))] = 3.
    if bad == 'attempts': r.attempts = 2
    if bad == 'total_reverse': r.distance = .16
    if bad == 'total_egress': remaining = .045
    if bad == 'radius': pose[1] = .5
    before = g.seen.copy(), g.log_odds.copy()
    assert not r.begin(StartupEgressChecker(g, [0., 0.]), pose, 0., remaining)
    assert np.array_equal(g.seen, before[0]) and np.array_equal(g.log_odds, before[1])


def test_wait_for_stop_and_recheck_changed_scan():
    c, g, n, pose = prepared(); r = n.startup_survey.reverse
    checker = StartupEgressChecker(g, [0., 0.])
    stage, command, _ = r.step('reverse_brake', checker, pose, [.02, 0.], .1, .4)
    assert stage == 'reverse_brake' and not command.any()
    stage, command, _ = r.step(stage, checker, pose, [0., 0.], .2, .4)
    stage, command, _ = r.step(stage, checker, pose, [0., 0.], .6, .4)
    assert command[0] < 0.
    g.log_odds[tuple(g.cells([-.11, 0.]))] = 3.
    stage, command, _ = r.step(stage, StartupEgressChecker(g, [0., 0.]), pose, [0., 0.], .7, .4)
    assert stage == 'reverse_observe' and not command.any()
    assert not r.permits(StartupEgressChecker(g, [0., 0.]), pose, [0., 0.], [-.06, 0.], .7, .4)


def test_only_owned_reverse_stage_can_emit_negative_and_forward_follower_unchanged():
    c, g, n, pose = prepared(); r = n.startup_survey.reverse
    n._grid = g; n._pose = pose; n.time_s = .4
    checker = StartupEgressChecker(g, [0., 0.])
    r.step('reverse_brake', checker, pose, [0., 0.], 0., .4)
    stage, command, reason = r.step('reverse_brake', checker, pose, [0., 0.], .4, .4)
    assert stage == 'reverse_retreat'
    n.startup_survey.stage = stage
    result = n.output(command, reason, {})
    assert result['command_vw'][0] < 0.
    assert result['controller_state']['local_control_margin_m'] == g.motion_margin
    for phase in ['relocate', 'survey', 'reverse_observe', 'complete']:
        n.scan_complete = phase == 'complete'; n.startup_survey.stage = phase
        result = n.output(command, reason, {})
        assert result['command_vw'] == [0., 0.]
    n.scan_complete = False; n.startup_survey.stage = 'reverse_retreat'
    assert n.output(command, 'unowned_reverse', {})['command_vw'] == [0., 0.]
    n.time_s = .5
    assert n.output(command, reason, {})['command_vw'] == [0., 0.]
    follower = TrajectoryFollower(c)
    _, info = follower.command(pose, np.array([pose, advance(pose, [-.1, 0.], 1.)]), [0., 0.])
    assert info['reason'] == 'nonforward_trajectory_rejected'


def test_reobservation_requires_new_scans_captured_after_stopping():
    c, g, n, pose = prepared(); r = n.startup_survey.reverse
    checker = StartupEgressChecker(g, [0., 0.])
    stage, _, _ = r.step('reverse_observe', checker, pose, [0., 0.], .5, .4, scan_time=.5)
    for stamp in [.6, .7, .8, .9, 1.]:
        stage, command, _ = r.step(stage, checker, pose, [0., 0.], stamp, .4, scan_time=.5)
        assert stage == 'reverse_observe' and not command.any()
    assert r.active
    for stamp in [1.1, 1.2, 1.3, 1.4, 1.6]:
        stage, _, _ = r.step(stage, checker, pose, [0., 0.], stamp, .4, scan_time=stamp)
    assert stage == 'seek_viewpoint' and not r.active


@pytest.mark.parametrize('key,value', [('speed_m_s', .07), ('maximum_attempts', 3),
    ('maximum_total_reverse_m', .21), ('distances_m', [.11]), ('settle_s', 0.), ('observe_s', .1)])
def test_reverse_configuration_bounds(tmp_path, key, value):
    c = copy.deepcopy(config()); c['startup_reverse_reobserve'][key] = value
    path = tmp_path / 'config.json'; path.write_text(json.dumps(c))
    with pytest.raises(ValueError): load_config(path)
