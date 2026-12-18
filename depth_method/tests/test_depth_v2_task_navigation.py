"""Task-pose connections, sweep failures and honest task-goal reporting."""
from copy import deepcopy
from pathlib import Path
import math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_lattice import route_waypoint
from rgbd_v2.plane_navigation import TwoPlaneMap, TwoPlaneChecker
from rgbd_v2.planner_adapter import RoutePlannerAdapter, NativeRouteChecker
from rgbd_v2.planner import Planner
from rgbd_v2.task_goal import task_goal_summary
from rgbdnav.planning import advance, wrap

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_two_plane_task_v2.json'


def fixture():
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=4.
    g=TwoPlaneMap(c);g.time=1.;g.free_at[:]=g.time
    b=TwoPlaneChecker(g,c['development']['stage2_navigation']['depth_v2'])
    return c,g,b


@pytest.mark.parametrize('start,goal,yaw',[
    ([0,0,0],[.7,.5,-1.2],True),
    ([0,0,0],[-.6,0,math.pi/2],True),
    ([0,0,0],[0,0,1.2],True),
    ([0,0,0],[0,0,1.2],False),
    ([.0441,-.0707,-1.1746],[.05995,-1.41102,-2.79495],True)])
def test_general_task_pose_connection_and_continuous_replay(start,goal,yaw):
    c,g,b=fixture();c['development']['stage2_navigation']['search']['soft_wall_budget_s']=2.
    r=RoutePlannerAdapter(c).route(b,start,goal,yaw)
    assert r['complete'] and r['reason']=='task_pose_connection'
    q=np.array(start,float);elapsed=0.
    for i,(v,dt) in enumerate(zip(r['commands'],r['durations_s'])):
        assert v[0]>=0
        elapsed+=dt
        assert b.motion(q,v,dt,evaluation_time_s=g.time+elapsed)
        q=advance(q,v,dt)
        np.testing.assert_allclose(q,r['path'][i+1],atol=1e-10)
    np.testing.assert_allclose(q[:2],goal[:2],atol=1e-10)
    if yaw: assert abs(wrap(q[2]-goal[2]))<1e-10
    assert not r['full_body_3d_checked']


def test_route_follower_keeps_the_initial_turn():
    c,_,b=fixture();r=RoutePlannerAdapter(c).route(b,[0,0,0],[.7,.5,-1.2],True)
    q=route_waypoint(r,np.zeros(3))
    np.testing.assert_allclose(q[:2],[0,0],atol=1e-10)
    assert q[2]>0 and r['commands'][0][0]==0


@pytest.mark.parametrize('goal_update', [0., .023])
def test_live_task_connection_does_not_repeat_consumed_turn_or_move_goal(goal_update):
    c,g,b=fixture();search=c['development']['stage2_navigation']['search']
    search.update(fresh_task_connection_on_map_update=True,soft_wall_budget_s=2.)
    p=RoutePlannerAdapter(c)
    start=np.array([.005115,-.009859,-1.193534])
    goal=np.array([.414811,-1.269178,-2.795456])
    first=p.route(b,start,goal,False)
    assert first['complete']
    current=np.array([.014011,-.032222,-1.232468])
    g.revision+=1;g.time+=.8;goal[0]+=goal_update
    second=p.route(b,current,goal,False)
    assert second['complete'] and not second['proposal_only']
    np.testing.assert_allclose(second['path'][-1][:2],goal[:2],atol=1e-10)
    bearing=math.atan2(goal[1]-current[1],goal[0]-current[0])
    assert abs(wrap(second['path'][1][2]-bearing))<1e-10
    # At the completed turn the follower must select the next forward edge.
    q=np.asarray(second['path'][1]);waypoint=route_waypoint(second,q)
    assert np.linalg.norm(waypoint[:2]-q[:2])>.1


def test_live_task_connection_rechecks_newly_occupied_path():
    c,g,b=fixture();search=c['development']['stage2_navigation']['search']
    search.update(fresh_task_connection_on_map_update=True,soft_wall_budget_s=2.)
    p=RoutePlannerAdapter(c);first=p.route(b,[0,0,0],[.8,0,0],True)
    assert first['complete']
    ij=g.cells([.8,0]);g.occupied[*ij,1]=True;g.revision+=1
    second=p.route(b,[.02,0,0],[.8,0,0],True)
    assert not second['complete'] and not second['proposal_only']


@pytest.mark.parametrize('turn,advance_expected',[(.01,True),(-.01,True),(.15,False),(-.15,False)])
def test_live_task_follower_consumes_only_settled_initial_turn(turn,advance_expected):
    c,_,b=fixture();search=c['development']['stage2_navigation']['search']
    search.update(consume_settled_task_turn=True,soft_wall_budget_s=2.)
    goal=[.8*math.cos(turn),.8*math.sin(turn),turn]
    r=RoutePlannerAdapter(c).route(b,[0,0,0],goal,False)
    waypoint=route_waypoint(r,np.zeros(3))
    assert (np.linalg.norm(waypoint[:2])>.1)==advance_expected
    assert r['commands'][0][0]==0


def test_settled_turn_does_not_skip_a_terminal_heading_or_changed_position():
    c,_,b=fixture();search=c['development']['stage2_navigation']['search']
    search.update(consume_settled_task_turn=True,soft_wall_budget_s=2.)
    r=RoutePlannerAdapter(c).route(b,[0,0,0],[0,0,.01],True)
    np.testing.assert_allclose(route_waypoint(r,np.zeros(3)),[0,0,.01])
    r=RoutePlannerAdapter(c).route(b,[0,0,0],[.8,.008,.01],False)
    np.testing.assert_allclose(route_waypoint(r,np.array([-.02,0,0]))[:2],[0,0])


@pytest.mark.parametrize('remaining', [.01, .08, -.04])
def test_native_residual_translation_does_not_turn_towards_old_turn_position(remaining):
    c,_,b=fixture();search=c['development']['stage2_navigation']['search']
    search.update(consume_settled_task_turn=True,track_task_turns_by_heading=True,soft_wall_budget_s=2.)
    r=RoutePlannerAdapter(c).route(b,[0,0,-.1],[.8,0,0],False)
    # Native feedback has drifted 3 cm while stopping the previous forward
    # command. Keep the absolute yaw and endpoint, never steer back to (0,0).
    pose=np.array([.03,0,-remaining]);waypoint=route_waypoint(r,pose)
    if abs(remaining)<=.015:assert waypoint[0]>.1
    else:
        # Nearest-sample selection may already advance to a forward segment;
        # either way, the guidance must not aim at the old XY behind us.
        assert waypoint[0]>=pose[0]
        if np.allclose(waypoint[:2],pose[:2]):assert abs(waypoint[2])<1e-10
    if remaining==.08:np.testing.assert_allclose(waypoint[:2],pose[:2],atol=1e-10)
    np.testing.assert_allclose(r['path'][-1][:2],[.8,0],atol=1e-10)


def alignment_policy(enabled=True):
    from rgbd_v2.policy import DepthV2Policy
    c,g,b=fixture();p=DepthV2Policy.__new__(DepthV2Policy)
    p.config=c;p.settings=c['development']['stage2_navigation'];p.close=c['development']['close_approach']
    p.settings['depth_v2']['align_with_native_stage_limits']=enabled
    p.checker=b;p.stage=3;p.current_applied=np.zeros(2);p.blocker=None
    return p,g


@pytest.mark.parametrize('enabled',[False,True])
@pytest.mark.parametrize('distance',[0.,.08])
def test_precision_turn_is_accepted_by_the_unchanged_stage_three_lease_limit(enabled,distance):
    p,_=alignment_policy(enabled)
    command=p._precision(np.zeros(3),np.array([distance*math.cos(.45),distance*math.sin(.45),.45]))
    assert command is not None and command[0]==0
    assert p._lease_safe(np.zeros(3),np.zeros(2),command)==(enabled or distance==0.)
    if enabled or distance==0.:assert 0<command[1]<=.2
    else:assert command[1]>.2


@pytest.mark.parametrize('rate',[-.25,.25])
def test_alignment_reobservation_request_is_bounded_and_recognized_by_receiver(monkeypatch,rate):
    from types import SimpleNamespace
    from femto_dev.stage2_nav3d import Nav3DPolicy
    p,_=alignment_policy()
    monkeypatch.setattr(Nav3DPolicy,'_align',lambda *args:np.array([0.,rate]))
    command=p._align(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]==0 and abs(command[1])==.2
    assert p._lease_safe(np.zeros(3),np.zeros(2),command)


def test_alignment_speed_bounding_does_not_bypass_a_new_obstacle(monkeypatch):
    from types import SimpleNamespace
    from femto_dev.stage2_nav3d import Nav3DPolicy
    p,g=alignment_policy();ij=g.cells([0,0]);g.occupied[*ij,0]=True;g.revision+=1
    monkeypatch.setattr(Nav3DPolicy,'_align',lambda *args:np.array([0.,.25]))
    command=p._align(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert not command.any() and p.status=='depth_v2_alignment_current_motion_not_certified'


def test_connector_does_not_skip_turn_sweep_collision():
    c,g,b=fixture();ij=g.cells([.39,.03]);g.occupied[*ij,0]=True;g.revision+=1
    native=NativeRouteChecker(b)
    # Both endpoints fit, but the rectangle corner hits during the turn.
    assert native.assess([0,0,0]).valid and native.assess([0,0,math.pi/2]).valid
    from rgbd_v2.goal_connection import GoalConnection
    from time import perf_counter
    connection=GoalConnection([0,0,0],[0,0,math.pi/2],True,.12,.3,3.)
    connection.run(native,1.5,perf_counter()+2.,1,None)
    assert connection.failed and connection.blocker.state.value=='OCCUPIED'


def test_initial_visibility_predicate_is_required():
    c,_,b=fixture();p=RoutePlannerAdapter(c);calls=[]
    p.start_motion_predicate=lambda q,v,t: calls.append((v,t)) or False
    r=p.route(b,[0,0,0],[0,.8,0],True)
    assert calls and not r['commands'] and not r['complete']


def test_partial_prefix_never_claims_blocked_dock_complete():
    c,g,b=fixture();ij=g.cells([1.,0]);g.occupied[*ij,1]=True;g.revision+=1
    r=RoutePlannerAdapter(c).route(b,[0,0,0],[1.,0,0],True)
    assert not r['complete'] and r['commands'] and r['progress_m']<.9


def test_connection_checks_future_evidence_expiry():
    c,g,b=fixture();g.free_at[:]=g.time-119.
    r=RoutePlannerAdapter(c).route(b,[0,0,0],[.8,.4,1.],True)
    assert not r['complete']


def test_soft_budget_resume_and_changed_goal_revalidation():
    _,g,b=fixture();p=Planner(NativeRouteChecker(b),horizon_m=3.,wall_budget_s=1e-9,
        minimum_work_units=1,direct_goal_connection=True)
    goal=[.8,.4,-1.]
    first=p.plan([0,0,0],goal,True)
    assert first['search_pending'] and not first['complete']
    for _ in range(50):
        r=p.plan([0,0,0],goal,True)
        if r['complete']:break
    assert r['complete'] and r['resumed_same_snapshot']
    changed=p.plan([0,0,0],[-.8,0,0],True)
    assert not changed['complete'] and not changed['resumed_same_snapshot']
    ij=g.cells([0,0]);g.occupied[*ij,0]=True;g.revision+=1
    changed=p.plan([0,0,0],goal,True)
    assert changed['reason']=='start_not_certified'


def packet():
    return dict(observation_time_s=10.,observation_sequence=100,goal_category='board',
        target_identity_anchor=True,target_confirmed=False,map_revision=7,
        measured_target=dict(time_s=8.,sequence=80,finite_surface_validated=True,
            center=[1,1,.8],surface=[.8,1,.7],normal=[-1,0]),
        docking_candidate_assessment=dict(goal_se2=[.4,1,0],standoff_m=.12),
        action_goal_assessment=dict(planning_goal_se2=[0.,1,0],planning_goal_role='target_corridor_entry'),
        stage2_route=dict(query_goal_se2=[0.,1,0],map_revision=7,requires_goal_yaw=True,
            complete=True,route_certified=True))


def test_object_entry_and_docking_pose_are_distinct():
    s=task_goal_summary(packet(),60.)
    assert s['object_center_xyz']==[1,1,.8] and s['docking_pose_se2']==[.4,1,0]
    assert s['planning_waypoint_se2']==[0,1,0] and s['waypoint_route_complete']
    assert not s['docking_pose_route_complete'] and not s['route_completion_is_task_completion']


@pytest.mark.parametrize('change',[{'target_identity_anchor':False},
    {'observation_time_s':70.},{'observation_sequence':79}])
def test_unlocalized_expired_or_future_target_never_gets_docking_goal(change):
    p=packet();p.update(change);s=task_goal_summary(p,60.)
    assert s['target_state']=='not_localized' and s['docking_pose_se2'] is None
    assert s['planning_waypoint_se2'] is None and not s['docking_pose_route_complete']


def test_unseen_target_exploration_is_not_arrival():
    p=packet();p['target_identity_anchor']=False
    p['action_goal_assessment']['planning_goal_role']='exploration'
    s=task_goal_summary(p,60.)
    assert s['planning_waypoint_se2'] is not None and s['object_center_xyz'] is None
    assert s['waypoint_route_complete'] and not s['docking_pose_route_complete']


@pytest.mark.parametrize('change',[{'map_revision':6},{'query_goal_se2':[2.,0,0]},{'proposal_only':True}])
def test_stale_or_different_route_cannot_claim_current_goal_complete(change):
    p=packet();p['stage2_route'].update(change)
    assert not task_goal_summary(p,60.)['waypoint_route_complete']
