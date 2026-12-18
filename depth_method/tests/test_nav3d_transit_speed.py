"""Long routes and speed must retain unknown, turn and brake interlocks."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d,Nav3DPolicy
from femto_dev.stage2_lattice import BodyLatticePlanner,route_waypoint
from rgbdnav.planning import advance


def candidate():
    return load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_r50.json')


class Corridor:
    def __init__(self,end=2.):
        self.end=end;self.calls=[];self.grid=SimpleNamespace(revision=7,geometry_epoch=2,time=12.)
    def motion(self,q,command,duration,details=False):
        self.calls.append((q.copy(),np.array(command),duration))
        endpoint=advance(q,command,duration);safe=endpoint[0]<=self.end
        report=None if safe else dict(reason='unobserved_new_3d_body_volume',time_into_motion_s=max(0.,(self.end-q[0])/max(command[0],1e-9)))
        return (safe,report) if details else safe
    def diagnostic(self,report):return report


def test_long_aligned_transit_is_checked_once_and_keeps_ordinary_node_durations():
    c=candidate();checker=Corridor();route=BodyLatticePlanner(c).route(checker,np.zeros(3),np.array([.9,0.,0.]),require_yaw=False)
    assert route['complete'] and route['progress_m']>.89 and len(checker.calls)==1
    assert route['route_method']=='measured_straight_corridor' and route['map_revision']==7
    q=np.zeros(3)
    for command,endpoint in zip(route['commands'],route['path'][1:]):
        q=advance(q,command,route['primitive_s']);assert np.allclose(q,endpoint)


def test_rejected_long_corridor_returns_only_separately_checked_prefix():
    checker=Corridor(.26);route=BodyLatticePlanner(candidate()).route(checker,np.zeros(3),np.array([.9,0.,0.]),require_yaw=False)
    assert not route['complete'] and np.isclose(route['progress_m'],.18)
    assert len(checker.calls)==2 and np.isclose(checker.calls[-1][2],1.5)
    assert route['blocker']['reason']=='unobserved_new_3d_body_volume'


def test_straight_shortcut_cannot_skip_current_view_rejection():
    checker=Corridor();planner=BodyLatticePlanner(candidate());planner.start_motion_predicate=lambda *args:False
    route=planner.route(checker,np.zeros(3),np.array([.9,0.,0.]),require_yaw=False,max_expansions=1)
    assert not route['commands'] and not route['complete']


def test_no_straight_shortcut_for_final_yaw_or_off_axis_goal():
    planner=BodyLatticePlanner(candidate());checker=Corridor()
    for goal,yaw in [(np.array([.9,0.,1.]),True),(np.array([.9,.2,0.]),False)]:
        assert planner._straight_prefix(checker,np.zeros(3),goal,yaw,0.) is None
    assert not checker.calls


def test_horizon_is_a_length_bound_even_for_distant_goal():
    c=candidate();c['development']['stage2_navigation']['search']['horizon_m']=.7
    route=BodyLatticePlanner(c).route(Corridor(),np.zeros(3),np.array([3.,0.,0.]),require_yaw=False)
    assert .6<route['progress_m']<=.7 and not route['complete']


def straight_route():
    return dict(path=[[k*.09,0.,0.] for k in range(6)],commands=[[.12,0.]]*5,tracking_lookahead_m=.30)


def test_tracking_advances_past_discretization_points_but_stops_before_turn():
    route=straight_route();assert np.isclose(route_waypoint(route,np.zeros(3))[0],.36)
    route['path'][2]=[.09,0.,.225];route['commands'][1]=[0.,.3]
    assert np.isclose(route_waypoint(route,np.zeros(3))[0],.09)


def test_tracking_does_not_cut_a_change_in_curvature():
    route=straight_route();route['commands'][1]=[.12,.3]
    assert np.isclose(route_waypoint(route,np.zeros(3))[0],.09)


def test_long_waypoint_allows_existing_speed_cap_and_still_obeys_gate(monkeypatch):
    p=Nav3DPolicy(candidate(),'board');checked=[]
    monkeypatch.setattr(p,'_gate',lambda q,c:checked.append(c.copy()) or True)
    old=straight_route();old['tracking_lookahead_m']=0.
    a=p._toward(np.zeros(3),route_waypoint(old,np.zeros(3)))
    b=p._toward(np.zeros(3),route_waypoint(straight_route(),np.zeros(3)))
    assert np.isclose(a[0],.072) and np.isclose(b[0],.12) and checked
    monkeypatch.setattr(p,'_gate',lambda *args:False)
    assert p._toward(np.zeros(3),route_waypoint(straight_route(),np.zeros(3))) is None


def guard_policy(monkeypatch,free_duration):
    p=Nav3DPolicy(candidate(),'board');p.route=None;p.next_optional_observation_s=0.;p.view_count=0;p.view_total_s=0.
    observed=[]
    def motion(q,c,t,details=False):
        safe=t<=free_duration;report=None if safe else dict(reason='unobserved_new_3d_body_volume')
        return (safe,report) if details else safe
    monkeypatch.setattr(p.checker,'motion',motion)
    monkeypatch.setattr(p.checker,'diagnostic',lambda r:r)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:observed.append(a[4]) or np.zeros(2))
    return p,observed


def test_far_unknown_does_not_preempt_certified_runway(monkeypatch):
    p,observed=guard_policy(monkeypatch,1.5);command=np.array([.12,0.])
    result=p._guard_exploration_prefix(SimpleNamespace(time_s=1.),np.zeros(3),True,np.array([.6,0.,0.]),command,True)
    assert np.array_equal(result,command) and not observed


def test_missing_near_runway_still_requests_observation(monkeypatch):
    p,observed=guard_policy(monkeypatch,.4)
    result=p._guard_exploration_prefix(SimpleNamespace(time_s=1.),np.zeros(3),True,np.array([.6,0.,0.]),np.array([.12,0.]),True)
    assert not result.any() and observed==['future_sweep_needs_observation']


def test_unproductive_view_does_not_permanently_exclude_measured_task_search(monkeypatch):
    p=Nav3DPolicy(candidate(),'board');p.stage=2;p.require_lateral_baseline=True;calls=[]
    monkeypatch.setattr(p,'_semantic_search_guidance',lambda *a:dict(goal=np.array([.6,0.,0.]),role='semantic_support_approach'))
    def search(*args,**kwargs):
        calls.append(True)
        return dict(path=[[0.,0.,0.]],commands=[],complete=False,map_revision=p.grid.revision,
            progress_m=0.,search_pending=True,blocker=None,exit_reason='soft_wall_budget_exhausted')
    monkeypatch.setattr(p.body_planner,'route',search)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:pytest.fail('Route was excluded before current-map search'))
    assert not p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True).any() and calls
    assert p.require_lateral_baseline and p.status=='nav3d_search_continues_with_new_depth'


@pytest.mark.parametrize('field,value',[('tracking_lookahead_m',float('nan')),('tracking_lookahead_m',2.)])
def test_tracking_configuration_is_bounded(tmp_path,field,value):
    c=candidate()['development']['stage2_navigation'];c['search'][field]=value
    path=tmp_path/'bad.json';path.write_text(json.dumps(c))
    with pytest.raises(ValueError):load_nav3d(path)


def test_native_job_loads_explicit_frozen_speed_candidate_and_checks_its_hash():
    import hashlib
    from femto_dev.stage2_nav3d import load_job_navigation_config
    root=Path(__file__).resolve().parents[1];path=root/'config/femto_stage2_nav3d_r50.json'
    job=dict(goal_profile='rgbd-stage2-nav3d-v5',nav3d_config_file=path.name,
        nav3d_config_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    settings=load_job_navigation_config(root,job)['development']['stage2_navigation']
    assert settings['search']['straight_prefix']['enabled'] and settings['implementation_revision'].startswith('repair-r50-')
    job['nav3d_config_sha256']='0'*64
    with pytest.raises(ValueError,match='hash mismatch'):load_job_navigation_config(root,job)


def test_legacy_job_keeps_default_while_wrong_profile_cannot_borrow_candidate():
    from femto_dev.stage2_nav3d import load_job_navigation_config
    root=Path(__file__).resolve().parents[1]
    job=dict(goal_profile='rgbd-stage2-nav3d-v5')
    assert load_job_navigation_config(root,job)['development']['stage2_navigation']['implementation_revision'].startswith('repair-r49-')
    job.update(goal_profile='rgbd-stage2-nav3d-v4',nav3d_config_file='femto_stage2_nav3d_r50.json')
    with pytest.raises(ValueError,match='revision differs'):load_job_navigation_config(root,job)
