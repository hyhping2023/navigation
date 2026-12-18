"""Semantic intent does not replace current clearance or docking acceptance."""
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy, load_nav3d
from test_stage2_bearings import setup, observe


def started_bearing(monkeypatch):
    c,g,m,rgb,d=setup();p=Nav3DPolicy(c,'board');p.stage=2;p.target_bearings=m
    observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),True)
    return p,m


def test_selected_bearing_intent_survives_source_recency_without_renewing_source(monkeypatch):
    p,m=started_bearing(monkeypatch)
    assert m.request(1.8,np.zeros(3)) is None
    before=p.semantic_search_state.copy()
    result=p._semantic_search_guidance(SimpleNamespace(time_s=1.8),np.zeros(3),True)
    assert result['role']=='semantic_support_heading'
    assert p.semantic_search_state['started']==before['started']==.5
    assert p.semantic_search_state['bearing_source_time_s']==before['bearing_source_time_s']==.5
    assert p.target.fix is None and not p.target.complete_anchor


def test_retained_bearing_still_requires_current_body_and_native_gates(monkeypatch):
    p,m=started_bearing(monkeypatch)
    attempts=[]
    monkeypatch.setattr(p,'_gate',lambda *a,**k:False)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:attempts.append(a[4]) or np.zeros(2))
    command=p._travel(SimpleNamespace(time_s=1.8),np.zeros(3),True)
    assert np.array_equal(command,[0.,0.]) and attempts==['semantic_heading_needs_measured_evidence']
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    command=p._travel(SimpleNamespace(time_s=1.9),np.zeros(3),True)
    assert command[0]==0 and 0<command[1]<=.25
    assert p.semantic_search_state['bearing_source_time_s']==.5


def test_retained_bearing_cannot_extend_original_execution_or_total_budget(monkeypatch):
    p,m=started_bearing(monkeypatch)
    result=p._semantic_search_guidance(SimpleNamespace(time_s=24.6),np.zeros(3),True)
    assert result==dict(hold=True) and p.semantic_search_state is None
    assert np.isclose(p.view_total_s,24.1)
    p,m=started_bearing(monkeypatch);p.view_total_s=44.
    assert p._semantic_search_guidance(SimpleNamespace(time_s=1.6),np.zeros(3),True)==dict(hold=True)
    assert p.stage2_failure=='nav3d_observation_total_budget_exhausted'
    assert p.target.fix is None and not p.target.complete_anchor


def test_legacy_bearing_mode_and_new_request_still_require_fresh_sources(monkeypatch):
    p,m=started_bearing(monkeypatch);p.settings['target_bearing_views']['retain_started_intent']=False
    assert p._semantic_search_guidance(SimpleNamespace(time_s=1.8),np.zeros(3),True)==dict(hold=True)
    assert p.semantic_search_state is None
    p.settings['target_bearing_views']['retain_started_intent']=True
    assert p._semantic_search_guidance(SimpleNamespace(time_s=1.9),np.zeros(3),True) is None
    assert p.semantic_search_state is None


def guided_controller(monkeypatch,role):
    p=Nav3DPolicy(load_nav3d(),'board');p.stage=2;p.grid.time=1.
    p.checker.anchor=np.zeros(3)
    # Explicitly exercise the R47 option; the default can independently change.
    p.settings['proactive_views_only_for_unguided_exploration']=True
    goal=np.array([.6,0.,0.]);long_queries=[];observations=[]
    monkeypatch.setattr(p,'_semantic_search_guidance',lambda *a,**k:dict(goal=goal,role=role))
    route=dict(path=[[0.,0.,0.],[.1,0.,0.]],commands=[[.08,0.]],complete=False,
        progress_m=.1,map_revision=p.grid.revision,requires_goal_yaw=False,
        blocker=None,exit_reason='soft_wall_budget_exhausted')
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:route)
    original=p.checker.motion
    def motion(pose,command,duration,*args,**kwargs):
        if np.isclose(duration,4.):long_queries.append(duration)
        return original(pose,command,duration,*args,**kwargs)
    monkeypatch.setattr(p.checker,'motion',motion)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:observations.append(a[4]) or np.zeros(2))
    return p,long_queries,observations


def test_measured_support_approach_uses_real_certified_short_step_before_optional_lookahead(monkeypatch):
    p,long_queries,observations=guided_controller(monkeypatch,'semantic_support_approach')
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert 0<command[0]<=.12 and not long_queries and not observations
    assert p._gate(np.zeros(3),command)
    assert p.target.fix is None and not p.target.complete_anchor


def test_unguided_exploration_preserves_optional_proactive_observation(monkeypatch):
    p,long_queries,observations=guided_controller(monkeypatch,'exploration')
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert np.array_equal(command,[0.,0.])
    assert long_queries==[4.] and observations==['future_sweep_needs_observation']


def test_guided_goal_cannot_bypass_a_current_prefix_rejection(monkeypatch):
    p,long_queries,observations=guided_controller(monkeypatch,'semantic_support_approach')
    monkeypatch.setattr(p,'_toward',lambda *a,**k:None)
    monkeypatch.setattr(p,'_certified_incremental_prefix',lambda *a,**k:None)
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert np.array_equal(command,[0.,0.]) and observations==['local_body_sweep_blocked']


def actual_entry():
    p=Nav3DPolicy(load_nav3d(),'board')
    goal=np.array([.1462685725544759,-1.4691247985084823,-2.8029959224775878])
    pose=np.array([.3990110394331199,-1.260757888342257,goal[2]+.07759785133796937])
    p.approach_corridor_prepared=False;p.approach_corridor_phase='heading'
    return p,pose,goal


def test_actual_finished_entry_heading_can_capture_inside_existing_forward_band():
    p,pose,goal=actual_entry();before=p.grid.revision
    selected,prepared=p._target_approach_goal(pose,goal)
    assert prepared and np.array_equal(selected,goal)
    d=p.approach_corridor_diagnostics
    assert d['lateral_m']>.1 and d['forward_capture_after_entry_heading']
    assert not d['motion_authority'] and p.grid.revision==before
    assert p.settings['target_approach_corridor']['entry_yaw_rad']==.08


def test_entry_capture_does_not_skip_cold_entry_or_unfinished_heading():
    p,pose,goal=actual_entry();p.approach_corridor_phase='position'
    assert not p._target_approach_goal(pose,goal)[1]
    p,pose,goal=actual_entry();pose[2]=goal[2]+.081
    assert not p._target_approach_goal(pose,goal)[1]
    assert p.approach_corridor_phase=='heading'


def test_finished_heading_cannot_capture_outside_original_lateral_band():
    p,pose,goal=actual_entry();normal=-np.array([np.cos(goal[2]),np.sin(goal[2])]);tangent=np.array([-normal[1],normal[0]])
    pose[:2]=goal[:2]+normal*.3+tangent*.25;pose[2]=goal[2]
    assert not p._target_approach_goal(pose,goal)[1]
    assert not p.approach_corridor_diagnostics['forward_capture_after_entry_heading']
