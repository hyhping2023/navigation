"""Unsafe-start observations must be map selected, bounded and scan driven."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.curvature_map import advance
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_observation import StartupObservation
from test_practical_motion import free_grid, geometry


def config():
    return load_config(Path(__file__).parents[1] / 'config/method_r16_startup_observation.json')


def obstacle_grid(c, x=.40):
    g = free_grid(c)
    g.log_odds[tuple(g.cells([x, 0.]))] = 3.
    return g


def target():
    return SimpleNamespace(confirmed=lambda t: False, pursuit=lambda t: None, center=None)


def observer(c, pose=np.zeros(3)):
    o = StartupObservation(c); o.initial_rotation_safe = False; o.activate(pose, 0.)
    return o


def test_safe_initial_position_skips_active_observations(monkeypatch):
    c = config(); g = free_grid(c); n = PracticalNavigator(c)
    monkeypatch.setattr(n, 'refresh_geometry', lambda *args: None)
    result = n.step(g, geometry(c, np.zeros(3), 0.), target(), 0.)
    assert result['reason'] == 'initial_panorama'
    assert n.startup_survey.observation.initial_rotation_safe is True
    assert not n.startup_survey.observation.active
    assert n.startup_survey.observation.action_id == 0
    assert result['command_vw'][0] == 0.


@pytest.mark.parametrize('obstacle_x,expected_sign', [(.40, -1), (-.42, 1)])
def test_translation_direction_is_selected_from_both_current_map_sweeps(obstacle_x, expected_sign):
    c = config(); g = obstacle_grid(c, obstacle_x); checker = StartupEgressChecker(g, [0., 0.])
    o = observer(c); o.station_peeks = {1, -1}
    assert not checker.rotation_clear([0., 0.])
    before = g.seen.copy(), g.log_odds.copy()
    assert o.select(checker, np.zeros(3), [0., 0.], .6)
    assert o.kind == 'translation' and o.sign == expected_sign
    evaluated = o.decision['candidates']
    assert any(e.get('distance_m', 0.) > 0 for e in evaluated)
    assert any(e.get('distance_m', 0.) < 0 for e in evaluated)
    assert np.array_equal(before[0], g.seen) and np.array_equal(before[1], g.log_odds)
    assert len(o.history) == 1  # A visited approach is not a prerequisite.


def test_partial_turns_can_acquire_scans_before_a_circle_is_certified():
    c = config(); g = obstacle_grid(c); checker = StartupEgressChecker(g, [0., 0.]); o = observer(c)
    assert not checker.rotation_clear([0., 0.])
    o.stage = 'observation_plan'
    command, reason = o.step(checker, np.zeros(3), [0., 0.], .4, .4, True, .6)
    assert reason == 'startup_observation_small_turn'
    assert command[0] == 0. and abs(command[1]) > 0.
    assert o.turn_actions == 1 and o.translation_actions == 0
    assert not o.ready


def test_new_obstacle_or_stale_scan_stops_an_observation():
    c = config(); g = obstacle_grid(c); checker = StartupEgressChecker(g, [0., 0.]); o = observer(c)
    o.stage = 'observation_plan'
    command, _ = o.step(checker, np.zeros(3), [0., 0.], .4, .4, True, .6)
    assert command[1] != 0.
    g.log_odds[tuple(g.cells([0., 0.]))] = 3.
    command, _ = o.step(StartupEgressChecker(g, [0., 0.]), np.zeros(3), [0., 0.], .5, .5, True, .6)
    assert not command.any() and o.stage == 'observation_hold'
    for t in [.6, .7, .8, .9]:
        command, _ = o.step(checker, np.zeros(3), [0., 0.], t, .4, False, .6)
        assert not command.any() and o.stage == 'observation_hold'
    assert not o.ready


def test_reverse_requires_current_known_body_and_owned_first_stage():
    c = config(); g = obstacle_grid(c); checker = StartupEgressChecker(g, [0., 0.]); n = PracticalNavigator(c)
    o = n.startup_survey.observation
    o.initial_rotation_safe = False; o.activate(np.zeros(3), 0.); o.station_peeks = {1, -1}
    o.stage = 'observation_plan'
    command, reason = o.step(checker, np.zeros(3), [0., 0.], .4, .4, True, .6)
    assert command[0] < 0.
    n._grid = g; n._pose = np.zeros(3); n.time_s = .4
    n.startup_survey.egress_anchor = np.zeros(2); n.startup_survey.stage = o.stage
    result = n.output(command, reason, {})
    assert result['command_vw'][0] < 0.
    assert result['controller_state']['bounded_startup_reverse_authorized']
    g.seen[tuple(g.cells([-.32, 0.]))] = 0.
    assert not o.permits(StartupEgressChecker(g, [0., 0.]), np.zeros(3), [0., 0.], command, .4, .6)
    g.seen.fill(1.)
    n.scan_complete = True
    assert n.output(command, reason, {})['command_vw'] == [0., 0.]
    n.scan_complete = False; n.startup_survey.stage = 'survey'
    assert n.output(command, reason, {})['command_vw'] == [0., 0.]
    n.startup_survey.stage = 'observation_move'; n.time_s = .5
    assert n.output(command, reason, {})['command_vw'] == [0., 0.]


def test_unsafe_start_peeks_then_reverses_without_forward_prerequisite_and_completes_panorama(monkeypatch):
    c = config(); g = obstacle_grid(c); n = PracticalNavigator(c)
    monkeypatch.setattr(n, 'refresh_geometry', lambda *args: None)
    pose = np.zeros(3); velocity = np.zeros(2); negative = False; peeks = False
    for tick in range(280):
        t = tick / 10
        result = n.step(g, geometry(c, pose, t), target(), t)
        assert result['failure'] is None, (tick, result['reason'], n.startup_survey.diagnostics())
        command = np.asarray(result['command_vw'])
        if result['reason'] == 'startup_observation_small_turn':
            peeks = True
            assert not n.scan_complete and n.covered.sum() == 0
        if command[0] < 0.:
            negative = True
            assert peeks and result['controller_state']['final_command_gate']['passed']
        if not negative: assert command[0] == 0.  # Rear is the first translation.
        for _ in range(3):
            velocity += np.clip(command - velocity, [-.02, -.05], [.02, .05])
            pose = advance(pose, velocity, 1 / 30)
        if n.scan_complete: break
    assert tick < 279 and negative and peeks
    assert n.startup_survey.panorama_completed and n.covered.sum() >= 11
    assert not n.startup_survey.observation.active
    assert n.startup_survey.observation.reverse_actions >= 1


def test_action_and_distance_budgets_do_not_allow_endless_observations():
    c = config(); g = obstacle_grid(c); o = observer(c)
    o.turn_actions = c['startup_active_observation']['maximum_peek_actions']
    o.translation_actions = c['startup_active_observation']['maximum_translation_actions']
    o.stage = 'observation_plan'; checker = StartupEgressChecker(g, [0., 0.])
    for stamp in [0., .5, 1., 1.5, 2.1]:
        command, _ = o.step(checker, np.zeros(3), [0., 0.], stamp, stamp, True, .6)
        assert not command.any()
    assert o.failed and not o.ready


def test_incremental_panorama_does_not_require_future_unknown_body_to_be_assumed_free():
    c = config(); g = free_grid(c)
    g.seen[tuple(g.cells([-.35, 0.]))] = 0.
    checker = StartupEgressChecker(g, [0., 0.]); o = observer(c)
    assert not checker.rotation_clear([0., 0.])
    before = g.seen.copy(), g.log_odds.copy()
    o.station_peeks = {1, -1}; o.stage = 'observation_plan'
    command, reason = o.step(checker, np.zeros(3), [0., 0.], .4, .4, True, .6)
    assert reason == 'startup_observation_incremental_panorama_ready'
    assert o.ready and not command.any()
    assert o.ready_kind == 'known_obstacle_circle_and_current_checked_prefix'
    assert np.array_equal(before[0], g.seen) and np.array_equal(before[1], g.log_odds)
    assert not checker.rotation_clear([0., 0.])
    # A real obstacle in the full rectangular sweep still rejects admission.
    blocked = StartupEgressChecker(obstacle_grid(c), [0., 0.])
    assert not o.incremental_survey_available(blocked, np.zeros(3), [0., 0.])


def test_turning_localization_jitter_is_not_charged_as_translation(monkeypatch):
    c = config(); g = obstacle_grid(c); n = PracticalNavigator(c)
    monkeypatch.setattr(n, 'refresh_geometry', lambda *args: None)
    for tick in range(12):
        pose = np.array([(-1.) ** tick * .002, 0., .015 * tick])
        result = n.step(g, geometry(c, pose, tick / 10), target(), tick / 10)
        assert result['command_vw'][0] == 0.
    assert n.startup_survey.observation.turn_actions > 0
    assert n.startup_survey.egress_distance == 0.


def test_slow_incremental_survey_counts_new_heading_but_not_oscillation():
    n = PracticalNavigator(config()); survey = n.startup_survey
    survey.observation.ready_kind = 'known_obstacle_circle_and_current_checked_prefix'
    for tick in range(41): survey.record_heading(n, np.array([0., 0., tick * .01]), tick / 10)
    progressed = n._survey_coverage_progress_time
    assert progressed >= 3.8 and not survey.panorama_completed
    # The first endpoint may finish the pending fine-angle increment.
    survey.record_heading(n, np.array([0., 0., .401]), 4.2)
    settled_progress = n._survey_coverage_progress_time
    for tick in range(43, 80):
        survey.record_heading(n, np.array([0., 0., .40 + (-1) ** tick * .001]), tick / 10)
    assert n._survey_coverage_progress_time == settled_progress <= 4.2


def test_stalled_incremental_survey_relocates_instead_of_repeating_station_peeks():
    c = config(); checker = StartupEgressChecker(obstacle_grid(c), [0., 0.]); o = observer(c)
    o.activate(np.zeros(3), 2., force_translation=True)
    assert o.select(checker, np.zeros(3), [0., 0.], .6)
    assert o.kind == 'translation' and o.sign < 0 and o.turn_actions == 0


@pytest.mark.parametrize('key,value', [('peek_angle_rad', .5), ('maximum_peek_actions', 7),
    ('maximum_translation_actions', 5), ('reverse_distances_m', [.2]), ('reverse_speed_m_s', .1),
    ('maximum_reverse_m', .4), ('observe_s', 0.)])
def test_configuration_bounds(tmp_path, key, value):
    c = config(); c['startup_active_observation'][key] = value
    file = tmp_path / 'config.json'; file.write_text(json.dumps(c))
    with pytest.raises(ValueError): load_config(file)
