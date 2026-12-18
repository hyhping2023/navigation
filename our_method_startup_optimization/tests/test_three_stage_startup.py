"""Unknown padding is a bounded phase-one permission, never a map edit."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rgbnav.arc_planner import checked_arc_prefix
from rgbnav.clearance_recovery import RecoveryChecker
from rgbnav.contracts import load_config
from rgbnav.curvature_map import advance
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.rotation_clearance import RotationClearance
from rgbnav.startup_egress import StartupEgressChecker
from test_practical_motion import free_grid, geometry


def config():
    return load_config(Path(__file__).parents[1] / 'config/method_r16_final.json')


def target():
    return SimpleNamespace(confirmed=lambda t: False, pursuit=lambda t: None, center=None)


def grid_with_rear_padding_hole(c):
    grid = free_grid(c)
    grid.seen[tuple(grid.cells([-.35, 0.]))] = 0.
    return grid


def test_unknown_padding_allows_forward_egress_without_rewriting_map():
    c = config(); g = grid_with_rear_padding_hole(c)
    before = g.seen.copy(), g.log_odds.copy()
    strict = RecoveryChecker(g); egress = StartupEgressChecker(g, [0., 0.])
    assert not strict.batch_poses([[0., 0., 0.]]).all()
    assert leased_motion_safe(egress, np.zeros(3), [0., 0.], [.12, 0.])
    assert egress.margin == strict.margin
    assert np.array_equal(before[0], g.seen) and np.array_equal(before[1], g.log_odds)


@pytest.mark.parametrize('bad', ['unknown_body', 'occupied_padding', 'radius', 'mostly_unknown_padding'])
def test_startup_exception_cannot_bypass_body_obstacles_or_bounds(bad):
    c = config(); g = free_grid(c); pose = np.zeros(3)
    if bad == 'unknown_body': g.seen[tuple(g.cells([0., 0.]))] = 0.
    if bad == 'occupied_padding': g.log_odds[tuple(g.cells([.32, 0.]))] = 3.
    if bad == 'radius': pose[0] = .46
    if bad == 'mostly_unknown_padding':
        g.seen.fill(0.)
        checker = RecoveryChecker(g)
        cells = checker.cells_under_body([0., 0.], 0., 0.)
        g.seen[tuple(cells.T)] = 1.
    assert not StartupEgressChecker(g, [0., 0.]).batch_poses([pose]).all()


def test_complete_braking_cannot_cross_startup_radius():
    c = config(); g = free_grid(c); checker = StartupEgressChecker(g, [0., 0.])
    assert checker.batch_poses([[.44, 0., 0.]]).all()
    assert not leased_motion_safe(checker, [.44, 0., 0.], [.12, 0.], [.12, 0.])


def test_stage_one_finds_viewpoint_and_surveys_before_navigation(monkeypatch):
    c = config(); g = grid_with_rear_padding_hole(c); n = PracticalNavigator(c)
    monkeypatch.setattr(n, 'refresh_geometry', lambda *args: None)
    pose, velocity = np.zeros(3), np.zeros(2); obj = target()
    assert not RotationClearance(g, RecoveryChecker(g)).clear(pose[:2])
    first = n.step(g, geometry(c, pose, 0.), obj, 0.)
    assert first['reason'] == 'startup_relocation_follow_route'
    assert first['controller_state']['task_stage']['index'] == 1
    assert first['controller_state']['startup_egress_certificate'] is not None
    path = n.startup_survey.path
    assert checked_arc_prefix(StartupEgressChecker(g, [0., 0.]), path)[1] is None
    assert RotationClearance(g, RecoveryChecker(g)).clear(path[-1, :2])
    for tick in range(260):
        result = first if tick == 0 else n.step(g, geometry(c, pose, tick / 10), obj, tick / 10)
        assert result['failure'] is None, result
        cmd = np.asarray(result['command_vw'])
        assert cmd[0] >= 0.
        if result['controller_state']['startup_egress_certificate'] is not None: assert cmd[0] <= .12
        for _ in range(3):
            velocity += np.clip(cmd - velocity, -np.array([.02, .05]), np.array([.02, .05]))
            pose = advance(pose, velocity, 1 / 30)
        if n.scan_complete: break
    assert tick < 259 and n.startup_survey.relocations == 1
    assert n.startup_survey.panorama_completed and n.covered.sum() >= 11
    assert result['controller_state']['task_stage']['index'] == 2
    assert result['controller_state']['startup_egress_certificate'] is None


def test_known_target_does_not_skip_stage_one_panorama(monkeypatch):
    c = config(); g = free_grid(c); n = PracticalNavigator(c); obj = target()
    obj.confirmed = lambda t: True
    monkeypatch.setattr(n, 'refresh_geometry', lambda *args: None)
    result = n.step(g, geometry(c, np.zeros(3), 0.), obj, 0.)
    assert not n.scan_complete and result['reason'] == 'initial_panorama'
    assert result['controller_state']['task_stage']['index'] == 1


def test_missing_initial_localization_cannot_create_an_egress_anchor():
    c=config();g=free_grid(c);g.seen.fill(0.);n=PracticalNavigator(c)
    geo=geometry(c,np.zeros(3),0.);geo.tracked=False
    result=n.step(g,geo,target(),0.)
    assert result['command_vw']==[0.,0.]
    assert n.startup_survey.egress_anchor is None
    assert result['controller_state']['startup_egress_certificate'] is None


@pytest.mark.parametrize('phase', ['travel', 'align'])
def test_startup_permission_is_revoked_for_navigation_and_alignment(phase):
    c = config(); g = grid_with_rear_padding_hole(c); n = PracticalNavigator(c)
    n.scan_complete = True; n.practical_phase = phase
    n._grid = g; n._pose = np.zeros(3); n.time_s = 0.
    n.startup_survey.egress_anchor = np.zeros(2); n.startup_survey.stage = 'relocate'
    result = n.output([.12, 0.], 'test_navigation', {})
    assert result['command_vw'] == [0., 0.]
    assert result['controller_state']['startup_egress_certificate'] is None


@pytest.mark.parametrize('correction',[False,True])
def test_final_alignment_is_reported_as_stage_three(correction):
    c = config(); g = free_grid(c); n = PracticalNavigator(c)
    n.scan_complete = True; n.practical_phase = 'align'
    if correction:n.practical_phase='travel';n.plan_info={'edge_position_correction':True}
    n._grid = g; n._pose = np.zeros(3); n.time_s = 0.
    result = n.output([0., .2], 'align_target_centerline', {})
    assert result['controller_state']['task_stage']['index'] == 3
    assert result['controller_state']['startup_egress_certificate'] is None


def test_original_096_can_start_with_a_short_observation_probe(monkeypatch):
    from r16_tools.diagnostic_folders import resolve
    from r16_tools.replay import restore
    folder=Path(__file__).parents[1]/'tests/fixtures/recorded_maps/startup096'
    rows=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
    c=config();g,pose=restore(folder,rows,rows[0],c);n=PracticalNavigator(c)
    before=g.seen.copy(),g.log_odds.copy()
    monkeypatch.setattr(n,'refresh_geometry',lambda *args:None)
    result=n.step(g,geometry(c,pose,0.),target(),0.)
    assert result['failure'] is None and result['command_vw'][0]>0.
    assert not n.scan_complete and n.startup_survey.probe_steps==1
    assert not n.startup_survey.planned_rotation_complete
    assert result['controller_state']['startup_egress_certificate'] is not None
    assert not RecoveryChecker(g).batch_poses([pose]).all()
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_phase_one_rotation_can_have_unknown_padding_but_not_unknown_body():
    c=config();g=free_grid(c);g.seen[tuple(g.cells([-.45,0.]))]=0.
    checker=StartupEgressChecker(g,[0.,0.])
    assert not RotationClearance(g,RecoveryChecker(g)).clear([0.,0.])
    assert checker.rotation_clear([0.,0.])
    g.seen[tuple(g.cells([-.35,0.]))]=0.
    assert not StartupEgressChecker(g,[0.,0.]).rotation_clear([0.,0.])


def test_phase_one_rotation_keeps_ordinary_occupied_padding():
    c=config();g=free_grid(c);g.log_odds[tuple(g.cells([-.45,0.]))]=3.
    assert not StartupEgressChecker(g,[0.,0.]).rotation_clear([0.,0.])


def test_complete_panorama_cannot_enter_stage_two_with_unknown_start_padding(monkeypatch):
    c=load_config(Path(__file__).parents[1]/'config/method_v76_three_stage_r16.json')
    g=grid_with_rear_padding_hole(c);n=PracticalNavigator(c);helper=n.startup_survey
    helper.stage='survey';helper.egress_anchor=np.zeros(2)
    n.scan_start=0.;n.covered[:]=True;n._survey_net_angle=2*np.pi
    monkeypatch.setattr(n,'refresh_geometry',lambda *args:None)
    result=n.step(g,geometry(c,np.zeros(3),10.),target(),10.)
    assert result['reason']=='startup_panorama_wait_for_navigation_clearance'
    assert not n.scan_complete and result['controller_state']['task_stage']['index']==1


def test_r16_viewpoint_uses_phase_one_rotation_rule(monkeypatch):
    c=load_config(Path(__file__).parents[1]/'config/method_v76_three_stage_r16.json')
    g=free_grid(c);g.seen[tuple(g.cells([-.45,0.]))]=0.
    n=PracticalNavigator(c);monkeypatch.setattr(n,'refresh_geometry',lambda *args:None)
    result=n.step(g,geometry(c,np.zeros(3),0.),target(),0.)
    assert result['reason']=='initial_panorama' and n.startup_survey.relocations==0
    assert result['controller_state']['startup_egress_certificate'] is not None


@pytest.mark.parametrize('change', [{'maximum_radius_m': 3.}, {'maximum_speed_m_s': .8},
                                   {'maximum_unknown_padding_fraction': .9}])
def test_unbounded_startup_permissions_rejected(tmp_path, change):
    c = config(); c['startup_egress'].update(change)
    p = tmp_path / 'bad.json'; p.write_text(json.dumps(c))
    with pytest.raises(ValueError, match='egress'): load_config(p)
