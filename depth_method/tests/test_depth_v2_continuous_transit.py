"""Motion outcomes, live obstacle vetoes and boundaries of committed transit."""
from pathlib import Path
from copy import deepcopy
import math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.continuous_transit import ContinuousTransit
from rgbd_v2.plane_navigation import TwoPlaneMap, TwoPlaneChecker
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.policy import DepthV2Policy
from rgbdnav.planning import advance

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_continuous_transit_v2.json'


def fixture(angle=.05, distance=1.):
    config=load_nav3d(PROFILE);config['mapping']['extent_m']=4.
    nav=config['development']['stage2_navigation'];nav['search']['soft_wall_budget_s']=2.
    grid=TwoPlaneMap(config);grid.time=1.;grid.free_at[:]=grid.time
    checker=TwoPlaneChecker(grid,nav['depth_v2'])
    pose=np.zeros(3);goal=np.array([distance*math.cos(angle),distance*math.sin(angle),angle])
    route=RoutePlannerAdapter(config).route(checker,pose,goal,False)
    transit=ContinuousTransit(nav['depth_v2']['continuous_transit'])
    assert route['complete']
    assert transit.begin(route,pose,goal,'target_approach',goal,1.,10,grid.geometry_epoch)
    policy=DepthV2Policy.__new__(DepthV2Policy)
    policy.checker=checker;policy.grid=grid;policy.current_applied=np.zeros(2);policy.stage=2;policy.blocker=None
    return transit,grid,policy,pose,goal,route


@pytest.mark.parametrize('angle',[-.10,-.05,0.,.05,.10])
def test_small_heading_error_travels_continuously_to_bounded_checkpoint(angle):
    transit,grid,policy,pose,goal,route=fixture(angle)
    first_checkpoint=transit.active['checkpoint'].copy()
    commands=[]
    for i in range(120):
        grid.time=1.+i*.1;grid.revision+=1;grid.free_at[:]=grid.time
        command=transit.command(pose,grid.time,10+i,not np.any(policy.current_applied),
                                lambda c:policy._gate(pose,c))
        if command is None:break
        commands.append(command.copy())
        pose=advance(pose,command,.1);policy.current_applied=command
    else:pytest.fail('Did not reach and observe the committed checkpoint')
    commands=np.array(commands);forward=np.flatnonzero(commands[:,0]>0)
    assert len(forward)>35 and np.all(np.diff(forward)==1)
    assert not np.any((commands[:,0]==0)&(abs(commands[:,1])>0))
    assert np.linalg.norm(pose[:2]-first_checkpoint[:2])<=.04
    assert np.linalg.norm(first_checkpoint[:2])==pytest.approx(.6)
    assert np.linalg.norm(pose[:2]-goal[:2])>.3
    assert transit.last['status']=='checkpoint_observed'
    assert not transit.last['motion_authority']


def test_large_initial_turn_is_still_checked_before_forward():
    transit,grid,policy,pose,_,_=fixture(.6)
    cmd=transit.command(pose,1.,10,True,lambda c:policy._gate(pose,c))
    assert cmd[0]==0 and cmd[1]>0
    assert transit.last['status']=='initial_heading'


@pytest.mark.parametrize('layer',[0,1])
def test_new_obstacle_vetoes_already_committed_route(layer):
    transit,grid,policy,pose,_,_=fixture(0.)
    assert transit.command(pose,1.,10,True,lambda c:policy._gate(pose,c))[0]>0
    ij=grid.cells([.14,0]);grid.occupied[*ij,layer]=True;grid.revision+=1
    cmd=transit.command(pose,1.1,11,False,lambda c:policy._gate(pose,c))
    assert not cmd.any() and transit.active is None
    assert transit.last['status']=='current_motion_not_certified'


def test_blocked_goal_prefix_only_moves_to_its_certified_endpoint():
    transit,grid,policy,pose,goal,route=fixture(0.)
    transit.reset('fixture')
    # This is an existing measured prefix, not permission to fill its blocker.
    prefix=deepcopy(route);prefix.update(reason='certified_task_pose_prefix_before_blocker',complete=False)
    prefix['path']=prefix['path'][:3];prefix['commands']=prefix['commands'][:2]
    endpoint=np.asarray(prefix['path'][-1])
    assert transit.begin(prefix,pose,goal,'target_corridor_entry',goal,1.,10,grid.geometry_epoch)
    np.testing.assert_allclose(transit.active['checkpoint'][:2],endpoint[:2])
    assert not transit.command(endpoint,1.1,11,False,lambda c:pytest.fail('Must stop at prefix end')).any()
    assert transit.active['phase']=='hold'
    transit.reset('old_opt_in_profile');transit.settings['allow_certified_blocked_prefix']=False
    assert not transit.begin(prefix,pose,goal,'target_corridor_entry',goal,1.,10,grid.geometry_epoch)


def test_expired_free_evidence_does_not_inherit_route_authority():
    transit,grid,policy,pose,_,_=fixture(0.)
    grid.time=122.;grid.revision+=1
    assert not transit.command(pose,122.,1220,True,lambda c:policy._gate(pose,c)).any()
    assert transit.active is None


@pytest.mark.parametrize('kind',['geometry','target_shift','target_yaw','missing_target','timeout'])
def test_context_change_returns_to_task_planner(kind):
    transit,grid,_,_,goal,_=fixture()
    epoch=grid.geometry_epoch;stamp=1.1
    if kind=='geometry':epoch+=1
    elif kind=='target_shift':goal[0]+=.11
    elif kind=='target_yaw':goal[2]+=.16
    elif kind=='missing_target':goal=None
    elif kind=='timeout':stamp=21.1
    assert not transit.context_valid(stamp,epoch,goal)
    assert transit.active is None


def test_small_target_jitter_does_not_move_checkpoint_or_reset_progress():
    transit,grid,policy,pose,goal,_=fixture()
    checkpoint=transit.active['checkpoint'].copy();identifier=transit.active['identifier']
    for i in range(15):
        live=goal.copy();live[0]+=.02*math.sin(i)
        assert transit.context_valid(1.+i*.1,grid.geometry_epoch,live)
        command=transit.command(pose,1.+i*.1,10+i,False,lambda c:policy._gate(pose,c))
        pose=advance(pose,command,.1)
    np.testing.assert_array_equal(transit.active['checkpoint'],checkpoint)
    assert transit.active['identifier']==identifier and transit.active['progress']>.1


def test_checkpoint_hold_needs_distinct_stopped_sources():
    transit,_,_,_,_,_=fixture(0.)
    pose=transit.active['checkpoint'].copy()
    for stamp in [1.,1.2,1.4]:
        assert not transit.command(pose,stamp,10,True,lambda c:True).any()
    assert transit.active is not None
    assert not transit.command(pose,1.5,11,False,lambda c:True).any()
    assert not transit.command(pose,1.6,12,True,lambda c:True).any()
    assert not transit.command(pose,1.7,13,True,lambda c:True).any()
    assert transit.command(pose,1.8,14,True,lambda c:True) is None


def test_deviation_brakes_without_using_old_reference_as_motion_permission():
    transit,_,_,_,_,_=fixture(0.)
    assert not transit.command(np.array([.1,.09,0]),1.1,11,False,
                               lambda c:pytest.fail('Should not certify a deviated route')).any()
    assert transit.last['status']=='route_deviation'


def test_false_localization_or_native_gate_blocks_forward():
    transit,_,_,pose,_,_=fixture(0.)
    calls=[]
    cmd=transit.command(pose,1.1,11,True,lambda c:calls.append(c) or False)
    assert calls and not cmd.any() and transit.active is None


def test_policy_keeps_route_across_periodic_updates_but_rechecks_each_command(monkeypatch):
    from types import SimpleNamespace
    from femto_dev.stage2_nav3d import Nav3DPolicy
    transit,grid,policy,pose,goal,route=fixture(.05)
    transit.reset('fixture')
    config=load_nav3d(PROFILE)
    policy.settings=config['development']['stage2_navigation']
    policy.close=config['development']['close_approach']
    policy.continuous_transit=transit;policy.stage=2;policy.terminal=False
    policy.view=None;policy.pending_observation=None;policy.preemptive_stop=None
    policy.route=None;policy.route_goal=goal;policy.action_audit={}
    policy.last_progress_pose=None;policy.last_progress_s=None
    policy.target=SimpleNamespace(complete_anchor=True,fix={'time_s':1.},goal=lambda:goal)
    policy.last_detection_s=1.;calls=[];local_checks=[]
    def original(*args):
        calls.append(True);policy.route=route
        policy.action_audit={'planning_goal_role':'target_approach'}
        return np.array([.12,0.])
    monkeypatch.setattr(Nav3DPolicy,'_travel',original)
    policy._start_motion_view_supported=lambda *args:local_checks.append(True) or True
    for i in range(20):
        frame=SimpleNamespace(time_s=1.+i*.1,sequence=10+i)
        policy.native_frame=frame;grid.time=frame.time_s
        if i:grid.revision+=1
        command=policy._regular_travel(frame,pose,False)
        assert command[0]>0
        pose=advance(pose,command,.1);policy.current_applied=command
    assert len(calls)==1 and len(local_checks)>=20
    policy._start_motion_view_supported=lambda *args:False
    frame=SimpleNamespace(time_s=3.,sequence=30);policy.native_frame=frame
    command=policy._regular_travel(frame,pose,False)
    assert not command.any() and policy.continuous_transit.active is None


def test_old_configuration_does_not_enable_transit():
    old=load_nav3d(PROFILE.parent/'femto_depth_v2_surface_contours_v1.json')
    assert not old['development']['stage2_navigation']['depth_v2'].get('continuous_transit',{}).get('enabled',False)


def test_native_entry_selects_the_prepared_revision():
    import importlib.util
    import sys
    scripts=PROFILE.parents[1]/'scripts'
    sys.path.insert(0,str(scripts))
    try:
        spec=importlib.util.spec_from_file_location('continuous_transit_entry',scripts/'run_depth_v2_continuous_transit.py')
        entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
        from launch_femto_nav3d import resolve_navigation_profile
        name,path=resolve_navigation_profile(PROFILE.parents[2],entry.REVISION,entry.PROFILE.name)
        assert load_nav3d(path)['development']['stage2_navigation']['revision']==entry.REVISION
        assert name==PROFILE.name
    finally:
        sys.path.remove(str(scripts))


@pytest.mark.parametrize('key,value',[('maximum_distance_m',2.),('blend_turn_rad',.5),
                                     ('transit_semantic_period_s',10.),('hold_s',0.)])
def test_excessive_transit_parameters_are_rejected(key,value):
    transit,*_=fixture()
    p=deepcopy(transit.settings);p[key]=value
    with pytest.raises(ValueError):ContinuousTransit(p)
