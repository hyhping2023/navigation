"""Behavior regressions for distant RGB detections without usable depth."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.range_aware_policy import RangeAwareViewPolicy
from rgbd_v4.range_aware_config import SETTINGS
from rgbd_v4.view_refresh_config import SETTINGS as PARENT_SETTINGS
from rgbd_v4.view_refresh_track import ViewRegionTrack
from rgbd_v4.receiver import V4Receiver
from test_v4_target_centered import setup_track


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.range_aware_policy as module
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v19.json')


@pytest.fixture
def policy(config):
    p=RangeAwareViewPolicy(config,'sink');p.stage=2;p.phase='transit'
    yield p
    p.shutdown()


def track(config,n=100):
    old,frame,mask=setup_track(config,np.tile([1.,0.,.8],(n,1)))
    return ViewRegionTrack(config,'sink',old.adapter,old.odometry),frame,mask


def observe(t,f,m,seq,stamp,pose=(0.,0.,0.)):
    f.sequence=seq;f.time_s=stamp
    return t.update_native(f,np.asarray(pose),[dict(mask=m,score=.99)])


@pytest.mark.parametrize('points',[0,1,19])
@pytest.mark.parametrize('moving',[False,True])
def test_complete_but_insufficient_depth_does_not_stop_or_spend_recovery(policy,points,moving):
    t,f,m=track(policy.config,points);policy.target=t
    route=np.array([[0.,0.],[.5,0.]])
    policy.transit_path=route;policy.transit_role='bearing_observation'
    policy.recovery.attempts=1
    for i in range(12):
        stamp=1.+i*.5;t.view_refresh_allowed_since_s=None if moving else 1.
        assert not observe(t,f,m,i+1,stamp)
        policy.current_applied=np.array([.06 if moving else 0.,0.])
        policy._stationary_since=None if moving else stamp
        assert policy._observe_current_view(f,np.zeros(3),not moving) is None
        assert t.latest_observation['complete_view'] and not t.latest_observation['metric_ready']
        assert policy.transit_path is route and policy.recovery.attempts==1
        assert t.fix is None and t.region is None and t.geometry_revision==0


@pytest.mark.parametrize('side',['left','right','top','bottom'])
def test_initial_crop_remains_bearing_without_blind_retreat(policy,side):
    t,f,m=track(policy.config);policy.target=t
    if side=='left':m[30:70,:100]=True
    if side=='right':m[30:70,100:]=True
    if side=='top':m[:50,80:120]=True
    if side=='bottom':m[50:,80:120]=True
    assert not observe(t,f,m,1,1.)
    assert policy._observe_current_view(f,np.zeros(3),True) is None
    assert policy._view_action is None and policy.recovery.attempts==0
    assert policy.transit_role!='view_retreat' and t.fix is None


def test_valid_moving_measurement_stops_then_needs_two_new_stopped_sources(policy):
    t,f,m=track(policy.config);policy.target=t
    assert not observe(t,f,m,1,1.)
    assert t.latest_observation['metric_ready'] and t.fix is None
    policy.current_applied=np.array([.06,0.])
    assert not policy._observe_current_view(f,np.zeros(3),False).any()
    assert policy.status=='v18_brake_for_complete_view'
    policy.current_applied=np.zeros(2);policy._stationary_since=1.2
    t.view_refresh_allowed_since_s=1.2
    assert not observe(t,f,m,2,1.3)
    assert not policy._observe_current_view(f,np.zeros(3),True).any()
    assert not observe(t,f,m,2,1.6)  # duplicate does not confirm
    assert observe(t,f,m,3,1.7)
    assert t.association_diagnostics['confirmation_sequences']==[2,3]
    assert policy._observe_current_view(f,np.zeros(3),True) is None


@pytest.mark.parametrize('new_observation',['no_depth','no_detection','cropped'])
def test_invalid_new_observation_revokes_previous_stop_readiness(policy,new_observation):
    t,f,m=track(policy.config);policy.target=t
    assert not observe(t,f,m,1,1.) and t.latest_observation['metric_ready']
    policy._view_action=dict(started_s=1.,yaw=.2,sequence=1)
    if new_observation=='no_depth':
        empty,_,_=track(policy.config,0);t.adapter.project=empty.adapter.project
    if new_observation=='cropped':m[30:70,:100]=True
    if new_observation=='no_detection':
        f.sequence=2;f.time_s=1.5;t.update_native(f,np.zeros(3),[])
    else:observe(t,f,m,2,1.5)
    assert not t.latest_observation['metric_ready']
    assert policy._observe_current_view(f,np.zeros(3),False) is None
    assert policy._view_action is None and t.fix is None


@pytest.mark.parametrize('age',[-.1,2.1])
def test_future_or_expired_metric_source_cannot_trigger_stop(policy,age):
    t,f,m=track(policy.config);policy.target=t
    observe(t,f,m,1,1.);assert t.latest_observation['metric_ready']
    assert policy._observe_current_view(SimpleNamespace(time_s=1.+age),np.zeros(3),False) is None


def test_different_instance_is_not_a_ready_measurement(config):
    t,f,m=track(config);t.view_refresh_allowed_since_s=1.
    assert not observe(t,f,m,1,1.);assert observe(t,f,m,2,1.5)
    old=t.center().copy();t.view_refresh_allowed_since_s=2.
    assert not observe(t,f,m,3,2.,(.5,0,0))
    assert not t.latest_observation['metric_ready']
    np.testing.assert_allclose(t.center(),old)


def test_metric_depth_dropout_restarts_pair_without_committing(config):
    t,f,m=track(config);t.view_refresh_allowed_since_s=1.
    projection=t.adapter.project
    assert not observe(t,f,m,1,1.)
    empty,_,_=track(config,0);t.adapter.project=empty.adapter.project
    assert not observe(t,f,m,2,1.5) and t.pending_view_measurement is None
    t.adapter.project=projection
    assert not observe(t,f,m,3,2.)
    assert observe(t,f,m,4,2.5)
    assert t.association_diagnostics['confirmation_sequences']==[3,4]


@pytest.mark.parametrize('condition',['free','obstacle','unknown','expired','dirty'])
def test_bearing_route_without_depth_still_requires_native_map_certificate(policy,condition):
    t,f,m=track(policy.config,0);policy.target=t;observe(t,f,m,1,100.)
    policy.grid.time=100.;policy.grid.current_pose=np.zeros(3)
    policy.grid.stable_free_at.fill(10.);policy.grid.local_free_at.fill(-np.inf)
    policy.grid.occupied.fill(False);policy.grid.revision+=1
    policy.odometry.stationary_rotation=False
    policy.transit_path=np.array([[0.,0.],[.5,0.]])
    policy.transit_role='bearing_observation'
    ij=policy.grid.cells(np.array([[.36,0.]]))[0];q=(ij[0],ij[1],0)
    if condition=='obstacle':policy.grid.occupied[q]=True
    elif condition=='unknown':policy.grid.stable_free_at[q]=-np.inf
    elif condition=='expired':policy.grid.stable_free_at.fill(-np.inf)
    elif condition=='dirty':policy.grid.dirty_mask[q]=True
    policy.grid.revision+=1
    command=policy._travel(f,np.zeros(3),True)
    assert (command[0]>0)==(condition=='free')
    assert t.fix is None and t.region is None
    if condition=='free':assert policy.status=='v4_semantic_exploration_transit'


def test_native_factory_and_receiver_load_v19(config):
    import rgbd_v4.range_aware_policy as module
    path=Path(module.__file__).parents[1]/'scripts/run_femto_nav3d_native.py'
    tree=ast.parse(path.read_text())
    setup=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and
        isinstance(n.test,ast.Call) and ast.unparse(n.test)=="config['development']['stage2_navigation'].get('v4', {}).get('enabled')")
    namespace=dict(config=config)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[setup],type_ignores=[])),str(path),'exec'),namespace)
    assert namespace['FemtoPolicy'] is RangeAwareViewPolicy
    assert namespace['FemtoReceiver'] is V4Receiver
    V4Receiver(config,'range-regression')


@pytest.mark.parametrize('case',['valid','uncertified','long_route'])
def test_v19_receiver_keeps_short_reverse_contract(config,case):
    from test_v4_view_refresh import packet
    from rgbd_v4.range_aware_config import REVISION
    p=packet(method_revision=REVISION,policy_revision=REVISION)
    if case=='uncertified':p['all_early_brakes_certified']=False
    if case=='long_route':p['v4']['stage2_reverse']['path_length_m']=1.
    assert V4Receiver(config,'test').offer(p,1.)==(case=='valid')


def test_new_goal_cannot_inherit_old_range_readiness(policy):
    t,f,m=track(policy.config);policy.target=t
    observe(t,f,m,1,1.);assert t.latest_observation['metric_ready']
    policy.reset_goal_observation('board')
    assert policy.target.latest_observation is None
    assert policy._observe_current_view(f,np.zeros(3),True) is None


def test_no_new_limits_and_range_unchanged(config):
    assert SETTINGS==PARENT_SETTINGS
    assert config['camera']['depth_max_m']==2.88
    import rgbd_v4.range_aware_policy as module
    root=Path(module.__file__).parents[1]/'config'
    parent=json.loads((root/'femto_depth_v4_target_centered_v18.json').read_text())
    current=json.loads((root/'femto_depth_v4_target_centered_v19.json').read_text())
    for key in ('revision','implementation_revision'):current[key]=parent[key]
    current['v4']['revision']=parent['v4']['revision']
    assert current==parent
