"""Observe from a stopped, still-recoverable pose before consuming a short prefix."""
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from femto_dev.stage2_evidence import PersistentEvidenceMap
from femto_dev.stage2_body import LayeredBodyChecker
from femto_dev.stage2_views3d import ObservationPlanner


def fixture():
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v5.json')
    c['mapping']['extent_m']=4.
    g=PersistentEvidenceMap(c);g.time=1.;g.free_at[:]=1.;g.revision+=1
    p=Nav3DPolicy(c,'board');p.stage=2;p.grid=g;p.checker=LayeredBodyChecker(g)
    return p,g


def test_unknown_future_prefix_brakes_before_searching_while_moving(monkeypatch):
    p,g=fixture();p.current_applied=np.array([.06,0.])
    monkeypatch.setattr(p.observation_planner,'select',lambda *a,**k:(_ for _ in ()).throw(AssertionError('search before stop')))
    command=p._guard_exploration_prefix(SimpleNamespace(time_s=1.),np.zeros(3),False,
        np.array([1.,0.,0.]),np.array([.06,0.]),True)
    assert not command.any() and p.preemptive_stop is not None
    assert p.status=='nav3d_preemptive_brake_for_observation'
    assert not p._resume_preemptive_stop(SimpleNamespace(time_s=1.1),np.zeros(3),False).any()
    calls=[]
    monkeypatch.setattr(p,'_begin_observation',lambda *args,**kwargs:calls.append(kwargs) or np.zeros(2))
    p.current_applied=np.zeros(2)
    p._resume_preemptive_stop(SimpleNamespace(time_s=1.2),np.zeros(3),True)
    assert calls[0]['proactive'] and p.preemptive_stop is None


def test_incremental_prefix_is_subject_to_the_same_early_observation_guard(monkeypatch):
    p,g=fixture();goal=np.array([1.,0.,0.]);p.exploration_departure={'heading_prepared':True}
    monkeypatch.setattr(p,'_certified_exploration_goal',lambda pose:goal)
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:dict(path=[[0.,0.,0.]],commands=[],
        complete=False,progress_m=0.,map_revision=g.revision,blocker=None,exit_reason='frontier_exhausted',requires_goal_yaw=False))
    monkeypatch.setattr(p,'_certified_incremental_prefix',lambda *args:np.array([.015,0.]))
    calls=[]
    monkeypatch.setattr(p,'_guard_exploration_prefix',lambda *args:calls.append(args[-1]) or np.zeros(2))
    assert not p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True).any()
    assert calls==[True]


def diagnostic_fixture(monkeypatch):
    import femto_dev.stage2_views3d as module
    p,g=fixture();g.seen[:]=2
    settings=g.config['development']['stage2_navigation']['views']
    settings.update(context_gain_weight=0.,measured_return_support=False,preturn_angles_rad=[math.pi/2],
        translation_durations_s=[2.,4.],translation_rates_rad_s=[0.],angles_rad=[-math.pi/2-.4],
        soft_search_budget_s=10.)
    monkeypatch.setattr(module,'potential_volume_visibility',lambda grid,pose,points:np.zeros(len(points),bool))
    return p,g,ObservationPlanner(g.config)


def test_zero_gain_exploration_is_explicitly_short_lateral_and_fully_certified(monkeypatch):
    p,g,planner=diagnostic_fixture(monkeypatch);before=g.free_at.copy()
    choice=planner.select(p.checker,np.zeros(3),np.array([[1.,0.,.8]]),[],p._gate,
        allow_diagnostic=True,diagnostic_translation_limit_m=.13,diagnostic_lateral_baseline_m=.08)
    assert choice is not None and choice['diagnostic_only'] and choice['predicted_blocker_gain']==0
    distance=sum(abs(edge['vw'][0])*edge['duration_s'] for edge in choice['commands'])
    assert .08<=abs(choice['pose'][1]) and distance<=.13
    assert np.array_equal(before,g.free_at)


def test_diagnostic_bounds_never_override_measured_occupancy(monkeypatch):
    p,g,planner=diagnostic_fixture(monkeypatch)
    cell=g.cells(np.array([0.,.35]));z=np.argmin(abs(g.z-.15));g.occupied[cell[0],cell[1],z]=True;g.revision+=1
    assert planner.select(p.checker,np.zeros(3),np.array([[1.,0.,.8]]),[],p._gate,
        allow_diagnostic=True,diagnostic_translation_limit_m=.13,diagnostic_lateral_baseline_m=.08) is None


def test_proactive_diagnostic_must_face_a_real_probe_even_when_return_prediction_is_unknown(monkeypatch):
    import femto_dev.stage2_views3d as module
    p,g,planner=diagnostic_fixture(monkeypatch)
    class NoPredictedReturn:
        sources=0;cloud=np.empty((0,3))
        def __init__(self,*args):pass
        def support(self,pose,points,visible):return np.zeros(len(points),bool)
        volume_support=support
    planner.settings['measured_return_support']=True
    monkeypatch.setattr(module,'MeasuredReturnSupport',NoPredictedReturn)
    monkeypatch.setattr(module,'potential_volume_visibility',lambda grid,pose,points:
        np.full(len(points),abs(pose[2])<.6 and abs(pose[1])>.08))
    choice=planner.select(p.checker,np.zeros(3),np.array([[1.,0.,.8]]),[],p._gate,
        allow_diagnostic=True,diagnostic_translation_limit_m=.13,diagnostic_lateral_baseline_m=.08,
        diagnostic_requires_visible_probe=True)
    assert choice and choice['diagnostic_only'] and abs(choice['pose'][2])<.6


def test_latched_entry_heading_tolerates_measurement_drift_within_existing_reset_boundary():
    p,_=fixture();p.approach_corridor_phase='heading'
    goal=np.array([.4,.06,0.])
    selected,prepared=p._target_approach_goal(np.zeros(3),goal)
    assert prepared and np.array_equal(selected,goal)
    assert not p.approach_corridor_diagnostics['motion_authority']


def test_prepared_entry_allows_the_small_bearing_correction_needed_to_reach_its_goal():
    p,_=fixture();p.approach_corridor_prepared=True
    goal=np.array([.3,.09,0.]);pose=np.array([0.,0.,math.atan2(.09,.3)])
    assert p._target_approach_goal(pose,goal)[1]
    assert p.close['yaw_tolerance_rad']==.012
