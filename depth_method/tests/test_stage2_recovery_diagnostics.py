"""A required baseline needs bounded diagnostic translation, never map carving."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from test_nav3d_preemptive_observation import diagnostic_fixture


def recovery(monkeypatch):
    import femto_dev.stage2_views3d as module
    p,g,planner=diagnostic_fixture(monkeypatch)
    class NoReturns:
        sources=0;cloud=np.empty((0,3))
        def __init__(self,*args):pass
        def support(self,pose,points,visible):return np.zeros(len(points),bool)
        volume_support=support
    planner.settings['measured_return_support']=True
    monkeypatch.setattr(module,'MeasuredReturnSupport',NoReturns)
    planner.settings.update(preturn_angles_rad=[math.pi/2],translation_durations_s=[4.],
        translation_rates_rad_s=[0.],angles_rad=[-math.pi/2])
    monkeypatch.setattr(module,'potential_volume_visibility',lambda grid,pose,points:
        np.full(len(points),abs(pose[1])>.15 and abs(pose[2])<.6))
    point=np.array([[1.,0.,.8]]);cell=g.cells(point[:,:2])[0]
    zi=int(np.floor((point[0,2]-g.p['z_min_m'])/g.z_resolution))
    g.free_at[cell[0],cell[1],zi]=-np.inf;g.seen[cell[0],cell[1],zi]=0
    p.require_lateral_baseline=True;p.observation_planner=planner
    p.blocker=dict(missing_xyz=point.tolist(),missing_xyz_count=1,reason='unobserved_new_3d_body_volume')
    choices=[]
    monkeypatch.setattr(p,'_activate_observation',lambda frame,pose,stopped,choice,reason:choices.append(choice) or np.zeros(2))
    return p,g,choices


def attempt(p):
    return p._begin_observation(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True,
        np.array([1.,0.,0.]),'measured_view_requires_lateral_baseline')


def test_required_recovery_can_select_a_fully_certified_zero_gain_lateral_diagnostic(monkeypatch):
    p,g,choices=recovery(monkeypatch);before=g.free_at.copy()
    assert not attempt(p).any() and len(choices)==1
    choice=choices[0]
    assert choice['diagnostic_only'] and choice['predicted_blocker_gain']==0
    assert abs(choice['pose'][1])>=.15
    assert sum(abs(e['vw'][0])*e['duration_s'] for e in choice['commands'])<=.24+1e-9
    assert choice['expected_execution_s']<=24 and not choice['preparatory']
    assert np.array_equal(before,g.free_at)


def test_old_unspecified_diagnostic_limit_has_no_required_lateral_candidate(monkeypatch):
    p,g,choices=recovery(monkeypatch)
    p.settings['views']['recovery_diagnostic_translation_limit_m']=0.
    assert not attempt(p).any() and not choices
    assert p.observation_planner.last_search['hypotheses']==0


def test_recovery_diagnostic_cannot_bypass_current_sweeps_or_native_gate(monkeypatch):
    p,g,choices=recovery(monkeypatch)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:False)
    assert not attempt(p).any() and not choices
    p,g,choices=recovery(monkeypatch)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:False)
    assert not attempt(p).any() and not choices


def test_existing_diagnostic_count_budget_also_limits_recovery(monkeypatch):
    p,g,choices=recovery(monkeypatch)
    p.diagnostic_view_count=p.settings['views']['maximum_diagnostic_views']
    assert not attempt(p).any() and not choices


def test_existing_total_observation_budget_also_limits_recovery(monkeypatch):
    p,g,choices=recovery(monkeypatch);p.view_total_s=45.
    monkeypatch.setattr(p.observation_planner,'select',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Budget exhausted')))
    assert not attempt(p).any() and not choices
    assert p.stage2_failure=='nav3d_observation_budget_exhausted'


def settings_file(tmp_path,**updates):
    source=Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v5.json'
    settings=json.loads(source.read_text());settings['views'].update(updates)
    p=tmp_path/'invalid_settings.json';p.write_text(json.dumps(settings));return p


def test_configuration_rejects_a_diagnostic_limit_smaller_than_required_baseline(tmp_path):
    p=settings_file(tmp_path,recovery_diagnostic_translation_limit_m=.13)
    with pytest.raises(ValueError,match='required visible lateral baseline'):load_nav3d(p)


def test_configuration_rejects_recovery_without_a_visible_actual_probe(tmp_path):
    p=settings_file(tmp_path,recovery_diagnostic_requires_visible_probe=False)
    with pytest.raises(ValueError,match='required visible lateral baseline'):load_nav3d(p)


@pytest.mark.parametrize('prefer_complete',[False,True])
def test_complete_lateral_view_can_take_priority_over_an_unproved_final_turn(monkeypatch,prefer_complete):
    import femto_dev.stage2_views3d as module
    p,g,choices=recovery(monkeypatch)
    planner=p.observation_planner
    planner.settings.update(translation_durations_s=[3.,4.],
        prefer_complete_lateral_diagnostic=prefer_complete,
        reserve_bounded_lateral_diagnostic_checks=2)
    class Returns:
        sources=1;cloud=np.zeros((1,3))
        def __init__(self,*args):pass
        def support(self,pose,points,visible):return visible & (abs(pose[1])>.23)
        volume_support=support
    monkeypatch.setattr(module,'MeasuredReturnSupport',Returns)
    original=p.checker.motion
    def reject_final_turn(pose,command,duration,details=False):
        if abs(pose[1])>.23 and command[0]==0:
            p.checker.last_reason='unobserved_new_3d_body_volume'
            return False
        return original(pose,command,duration,details=details)
    monkeypatch.setattr(p.checker,'motion',reject_final_turn)
    before=g.free_at.copy();assert not attempt(p).any() and len(choices)==1
    choice=choices[0]
    assert planner.last_search['fallback_prechecks']>0
    if prefer_complete:
        assert choice['diagnostic_only'] and not choice['preparatory']
        assert choice['ultimate_view_certified'] and abs(choice['pose'][1]-.18)<1e-9
    else:
        assert choice['preparatory'] and not choice['ultimate_view_certified']
    assert np.array_equal(before,g.free_at)
