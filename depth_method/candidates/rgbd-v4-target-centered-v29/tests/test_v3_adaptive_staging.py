"""Bounded handover selection, route authority, and original entry contracts."""
import json,math
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_circular_navigation import config,policy,field
from test_v3_staging_entry_scope import target
from test_v3_staging_reselection import measured_target
from rgbd_v3.staging_search import candidates,motion_time
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import ReservedRoutes
import rgbd_v3.policy as module


SETTINGS=dict(step_m=.025,boundary_refinement_m=.005,lateral_offsets_m=[0.,-.04,.04])


def test_scan_extends_beyond_old_short_list_without_moving_goal():
    goal=np.array([1.,2.,0.]);original=goal.copy()
    c=SimpleNamespace(clear=lambda p:p[0]<.48)
    points,stats=candidates(c,goal,.08,.8,SETTINGS)
    assert min(q[0] for q in points)>.52
    assert min(q[0] for q in points)<.525
    assert np.array_equal(goal,original) and stats['blocked_endpoints']>0


def test_search_preserves_distance_limit_and_all_returned_clearances():
    circle=field();goal=np.array([.4,0.,.6])
    points,_=candidates(circle,goal,.08,.8,SETTINGS)
    assert points and all(.08<=length<=.8 and circle.clear(p) for length,_,p in points)


def test_disconnected_free_intervals_are_not_assumed_monotonic():
    c=SimpleNamespace(clear=lambda p:.24<-p[0]<.32 or .55<-p[0]<.65)
    points,_=candidates(c,np.zeros(3),.08,.8,SETTINGS)
    assert any(.24<length<.32 for length,_,p in points)
    assert any(.55<length<.65 for length,_,p in points)


def test_lateral_candidates_do_not_change_final_goal_or_heading():
    goal=np.array([0.,0.,math.pi/2])
    points,_=candidates(SimpleNamespace(clear=lambda p:p[0]>.03),goal,.08,.8,SETTINGS)
    assert points and all(offset==-.04 and p[2]==goal[2] for _,offset,p in points)
    assert np.array_equal(goal,[0,0,math.pi/2])


@pytest.mark.parametrize('minimum,maximum',[(0.,.8),(-1.,.8),(.9,.8)])
def test_invalid_distance_range_is_rejected(minimum,maximum):
    with pytest.raises(ValueError):candidates(field(),np.zeros(3),minimum,maximum,SETTINGS)


def test_unknown_map_never_produces_a_handover():
    c=CircleMap(np.zeros((100,100),bool),np.zeros((100,100),bool),[-2.5,-2.5],.05,.44)
    points,_=candidates(c,np.zeros(3),.08,.8,SETTINGS)
    assert not points


def test_cost_accounts_for_slower_entry_and_only_known_exit():
    cfg=dict(transit_speed_m_s=.15,precision_speed_m_s=.03,exit_speed_m_s=.03)
    route=np.array([[0.,0.],[.6,0.]]);entry=np.array([[.6,0.,0.],[.9,0.,0.]])
    a=motion_time(np.zeros(3),route,entry,cfg);b=motion_time(np.zeros(3),route,entry,cfg,True)
    assert a['transit_s']==pytest.approx(4.) and a['entry_s']==pytest.approx(10.)
    assert a['exit_s']==0 and b['exit_s']==pytest.approx(10.)


def test_cost_includes_route_turns_and_staging_orientation():
    cfg=dict(transit_speed_m_s=.15,precision_speed_m_s=.03,exit_speed_m_s=.03)
    t=motion_time([0,0,0],np.array([[0,0],[0,.5],[.5,.5]]),np.array([[.5,.5,math.pi/2],[.5,.7,math.pi/2]]),cfg)
    assert t['transit_turn_s']==pytest.approx(math.pi/.4)
    assert t['entry_turn_s']==pytest.approx(math.pi/2/.2)


def wall_routes(policy,monkeypatch):
    c=field();hit=np.zeros(c.shape,bool);hit[c.cell([.70,0])[0]:,:]=True
    c=CircleMap(np.ones_like(hit),hit,c.origin,c.resolution,policy.radius)
    routes=ReservedRoutes(c,.015);monkeypatch.setattr(policy,'_planning_circle',lambda:routes)
    return c,routes


def test_farther_handover_is_selected_when_all_old_endpoints_blocked(policy,monkeypatch):
    goal=target(policy);c,routes=wall_routes(policy,monkeypatch)
    assert all(not c.clear(goal-[length,0,0]) for length in (.08,.13,.18,.28))
    assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.5,0,0]))
    d=policy.staging_selection_diagnostic
    assert d['selected_length_m']>.28 and d['selected_length_m']<=.8
    assert all(c.segment(a,b) for a,b in zip(policy.transit_path[:-1],policy.transit_path[1:]))
    assert not policy.entry_committed and d['entry_committed'] is False


def test_remote_selection_still_defers_rectangular_entry_check(policy,monkeypatch):
    target(policy);wall_routes(policy,monkeypatch)
    monkeypatch.setattr(module,'path_clear',lambda *a:(_ for _ in ()).throw(AssertionError('remote entry')))
    assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.5,0,0]))
    assert not policy.entry_committed


def test_clear_handover_without_route_is_rejected(policy,monkeypatch):
    target(policy);_,routes=wall_routes(policy,monkeypatch)
    monkeypatch.setattr(routes,'plan',lambda *a:None)
    assert not policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.5,0,0]))
    assert policy.staging_selection_diagnostic['route_rejected']>0


def test_open_space_does_not_force_long_slow_entry(policy):
    target(policy)
    assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([.3,0,0]))
    assert policy.staging_selection_diagnostic['selected_length_m']<.15
    assert policy.staging_selection_diagnostic['lower_bound_pruned']>0


def test_known_followup_only_changes_time_ranking_not_exit_authority(policy):
    target(policy);policy.set_followup_goal('sink')
    assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.3,0,0]))
    assert policy.staging_selection_diagnostic['known_followup_exit_in_cost']
    assert policy.staging_selection_diagnostic['estimated_parts_s']['exit_s']>0
    assert not policy._reverse_command_allowed(np.array([-.01,0]))


def test_local_reselection_can_search_beyond_old_38cm_extent(policy,monkeypatch):
    measured_target(policy,[.14,.16,0.])
    original=module.path_clear
    monkeypatch.setattr(module,'path_clear',lambda c,p,m:bool(np.linalg.norm(p[-1,:2]-p[0,:2])>.46 and original(c,p,m)))
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3)) is None
    assert policy.stage==2 and policy.local_staging_reposition and policy.entry_replans==1
    assert policy.staging_selection_diagnostic['selected_length_m']>.38
    assert not policy.entry_committed


def test_adaptive_selection_diagnostics_are_json_serializable(policy):
    target(policy);assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.3,0,0]))
    assert json.loads(json.dumps(policy.staging_selection_diagnostic))['source_sequence']==10


def test_map_and_unknown_flags_are_unchanged_by_search(policy):
    target(policy);hit=policy.grid.occupied.copy();free=policy.grid.free_at.copy()
    policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.3,0,0]))
    assert np.array_equal(hit,policy.grid.occupied) and np.array_equal(free,policy.grid.free_at)


def test_connector_geometry_reused_only_at_identical_start(policy,monkeypatch):
    _,routes=wall_routes(policy,monkeypatch)
    start=np.array([.70-policy.radius-.008,0.])
    assert routes.plan(start,[-.5,0]) is not None
    cached=routes._connector_cache
    assert routes.plan(start,[-.6,.1]) is not None and routes._connector_cache is cached
    assert routes.plan(start-[.001,0],[-.5,0]) is not None
    assert routes._connector_cache is not cached


def test_new_map_route_object_does_not_inherit_connector_cache(policy,monkeypatch):
    circle,routes=wall_routes(policy,monkeypatch)
    start=np.array([.70-policy.radius-.008,0.])
    assert routes.plan(start,[-.5,0]) is not None and routes._connector_cache is not None
    changed=CircleMap(~circle.blocked,circle.blocked,circle.origin,circle.resolution,circle.radius)
    next_routes=ReservedRoutes(changed,.015)
    assert next_routes._connector_cache is None
