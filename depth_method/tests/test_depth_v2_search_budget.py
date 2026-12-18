"""An expensive start proof must not starve all subsequent safe edges."""
from types import SimpleNamespace
from dataclasses import replace
import pytest
import rgbd_v2.planner as module
import rgbd_v2.planner_adapter as adapter_module
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.contracts import Query,State
from rgbd_v2.planner import Planner
from rgbd_v2.swept_checker import SweptChecker
from test_depth_v2_geometry import world,execution,obstacle
from test_depth_v2_forward_handoff import verified_config


@pytest.mark.parametrize('allowance,blocked',[(0,False),(1,False),(1,True)])
def test_one_bounded_work_unit_after_expensive_start_proof(monkeypatch,allowance,blocked):
    _,layers=world()
    if blocked:obstacle(layers,[.4,0,.15])
    clock=[0.];checker=SweptChecker(layers,execution());original=checker.assess
    def expensive(pose):
        result=original(pose);clock[0]+=1.;return result
    checker.assess=expensive
    monkeypatch.setattr(module,'time',SimpleNamespace(perf_counter=lambda:clock[0]))
    planner=Planner(checker,wall_budget_s=.2,minimum_work_units=allowance)
    result=planner.plan([0,0,0],[1,0,0])
    assert bool(result['commands']) is bool(allowance and not blocked)
    if result['commands']:assert result['commands']==[[.12,0.]] and result['durations_s']==[.75]
    assert not result['motion_authority']


@pytest.mark.parametrize('side',[1.,-1.])
def test_root_actions_rotate_fairly_across_new_maps_without_reusing_authority(monkeypatch,side):
    _,layers=world();checker=SweptChecker(layers,execution());original=checker.assess;clock=[0.]
    def expensive(pose):
        result=original(pose);clock[0]+=1.;return result
    checker.assess=expensive;monkeypatch.setattr(module,'time',SimpleNamespace(perf_counter=lambda:clock[0]))
    planner=Planner(checker,wall_budget_s=.2,minimum_work_units=1,progressive_root_search=True)
    results=[]
    for i in range(3):
        layers.update(replace(layers.snapshot,version=replace(layers.snapshot.version,revision=i+1)))
        result=planner.plan([0,0,0],[0,side,0],require_yaw=False);results.append(result)
        if result['commands']:break
    assert not results[0]['commands']
    assert results[-1]['commands'] and results[-1]['commands'][0][1]*side>0
    assert not results[-1]['resumed_same_snapshot'] and not results[-1]['motion_authority']


def adapter_fixture(monkeypatch):
    _,layers=world();native=SweptChecker(layers,execution());original=native.assess;clock=[0.]
    def expensive(pose):
        result=original(pose);clock[0]+=1.;return result
    native.assess=expensive
    monkeypatch.setattr(module,'time',SimpleNamespace(perf_counter=lambda:clock[0]))
    monkeypatch.setattr(adapter_module,'NativeRouteChecker',lambda checker:native)
    config=verified_config();search=config['development']['stage2_navigation']['search']
    search.update(goal_session_reuse_distance_m=.05,goal_session_reuse_yaw_rad=.08,
                  resume_proposals_across_map_updates=False)
    wrapper=SimpleNamespace(v2=dict(minimum_search_work_units=1,progressive_root_search=True),
        grid=SimpleNamespace(revision=1,geometry_epoch=0,time=0.),diagnostic=lambda:None)
    return RoutePlannerAdapter(config),wrapper,native,layers


@pytest.mark.parametrize('side',[1.,-1.])
def test_small_measured_goal_updates_do_not_restart_the_same_failed_root_action(monkeypatch,side):
    adapter,wrapper,native,layers=adapter_fixture(monkeypatch);result=None
    for i in range(4):
        wrapper.grid.revision=i+1
        layers.update(replace(layers.snapshot,version=replace(layers.snapshot.version,revision=i+1)))
        result=adapter.route(wrapper,[0,0,0],[0,side*(1.+i*.001),0],require_yaw=False)
        if result['commands']:break
    assert len(adapter.sessions)==1 and result['commands'] and result['commands'][0][1]*side>0
    assert result['goal_session_reused_with_measured_update']
    assert result['query_goal_se2'][1]==pytest.approx(side*(1.+i*.001))
    assert not result['resumed_same_snapshot'] and not result['motion_authority']


def test_distant_goals_keep_distinct_search_sessions(monkeypatch):
    adapter,wrapper,_,_=adapter_fixture(monkeypatch)
    adapter.route(wrapper,[0,0,0],[0,1.,0],False)
    result=adapter.route(wrapper,[0,0,0],[0,-1.,0],False)
    assert len(adapter.sessions)==2 and not result['goal_session_reused_with_measured_update']


def test_reused_goal_proposal_still_rejects_a_newly_unproved_current_prefix(monkeypatch):
    adapter,wrapper,native,layers=adapter_fixture(monkeypatch)
    adapter.settings['resume_proposals_across_map_updates']=True
    first=adapter.route(wrapper,[0,0,0],[1.,0,0],False)
    assert first['commands']
    wrapper.grid.revision=2
    layers.update(replace(layers.snapshot,version=replace(layers.snapshot.version,revision=2)))
    native.motion=lambda *args,**kwargs:(False,Query(State.UNKNOWN,'new_required_volume_unproved'))
    second=adapter.route(wrapper,[0,0,0],[1.001,0,0],False)
    assert second['goal_session_reused_with_measured_update'] and not second['commands'] and not second['complete']
    assert not second['resumed_proposal_tree'] and not second['motion_authority']


def test_goal_session_reuse_has_a_fixed_small_bound(monkeypatch):
    adapter,wrapper,_,_=adapter_fixture(monkeypatch)
    adapter.settings['goal_session_reuse_distance_m']=.051
    with pytest.raises(ValueError,match='Bounded goal-session'):
        adapter.route(wrapper,[0,0,0],[0,1.,0],False)
