"""A view must fit its remaining budget; observation does not consume advance time twice."""
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy
from test_nav3d_preemptive_observation import fixture,diagnostic_fixture


def test_long_certified_view_is_rejected_when_remaining_budget_cannot_hold_it(monkeypatch):
    p,g,planner=diagnostic_fixture(monkeypatch)
    options=dict(allow_diagnostic=True,diagnostic_translation_limit_m=.13,diagnostic_lateral_baseline_m=.08)
    point=np.array([[1.,0.,.8]])
    assert planner.select(p.checker,np.zeros(3),point,[],p._gate,**options) is not None
    assert planner.select(p.checker,np.zeros(3),point,[],p._gate,
        remaining_execution_budget_s=4.,**options) is None
    assert planner.last_search['execution_budget_s']==4.


def test_policy_passes_the_actual_unspent_total_budget_to_view_search(monkeypatch):
    p,g=fixture();p.view_total_s=40.;calls=[]
    p.observation_planner.last_search={'reason':'no_certified_candidate_in_bounded_search'}
    monkeypatch.setattr(p.observation_planner,'select',lambda *args,**kwargs:calls.append(kwargs) or None)
    p._begin_observation(SimpleNamespace(time_s=1.),np.zeros(3),True,np.array([1.,0.,0.]),'test')
    assert calls[0]['remaining_execution_budget_s']==5.
    assert p.view_total_s==40.


def activate_paused_support(monkeypatch,total=0.):
    p,g=fixture();p.view_total_s=total
    p.semantic_search_state=dict(mode='advance',started=0.,last_progress_s=.1,
        instance_id=0,goal=[1.,0.,0.],anchor_id=0)
    monkeypatch.setattr(p,'_execute_observation',lambda *args:np.zeros(2))
    choice=dict(pose=[0.,0.,0.],commands=[],probes=[],context_probes=[],predicted_gain=0.)
    p._activate_observation(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True,choice,'test')
    return p,g


def test_support_advance_resumes_its_original_unspent_time_after_a_view(monkeypatch):
    p,g=activate_paused_support(monkeypatch)
    g.current_pose=np.array([.02,.03,0.])
    p._finish_view(SimpleNamespace(time_s=8.),'nav3d_observation_timeout')
    state=p.semantic_search_state
    assert p.view_total_s==7. and state['started']==7. and state['last_progress_s']==7.1
    assert state['excluded_observation_s']==7. and 8.-state['started']==1.
    assert state['progress_pose']==g.current_pose.tolist()
    assert 'advance_clock_paused_at' not in state


def test_pausing_support_clock_cannot_reset_or_extend_the_global_view_budget(monkeypatch):
    p,g=activate_paused_support(monkeypatch,44.5)
    command=Nav3DPolicy._execute_observation(p,SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert not command.any() and p.stage2_failure=='nav3d_observation_total_budget_exhausted'
    assert p.view_total_s==45.5 and p.semantic_search_state['excluded_observation_s']==1.
