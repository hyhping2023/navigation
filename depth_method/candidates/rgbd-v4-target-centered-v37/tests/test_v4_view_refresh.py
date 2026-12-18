"""Regressions for cropped initialization, stable commits and signed transit."""
import ast
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.view_refresh_track import ViewRegionTrack
from rgbd_v4.view_refresh_policy import ViewRefreshPolicy
from rgbd_v4.view_refresh_config import REVISION, SETTINGS
from rgbd_v4.staging_plan_config import SETTINGS as OLD_SETTINGS
from rgbd_v4.receiver import V4Receiver
from rgbd_v4.target import TargetTrack
from rgbdnav.planning import advance
import rgbd_v4.view_refresh_policy as module
from test_v4_target_centered import setup_track


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v18.json')


@pytest.fixture
def policy(config):
    p=ViewRefreshPolicy(config,'sink');p.stage=2;p.phase='transit'
    yield p
    p.shutdown()


def tracker(config):
    parent,frame,mask=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    track=ViewRegionTrack(config,'sink',parent.adapter,parent.odometry)
    return track,frame,mask


def send(t,f,m,seq,stamp,pose=(0.,0.,0.)):
    f.sequence=seq;f.time_s=stamp
    return t.update_native(f,np.array(pose),[dict(mask=m,score=.99)])


def confirm(t,f,m,stamp=1.,pose=(0.,0.,0.)):
    t.view_refresh_allowed_since_s=stamp
    assert not send(t,f,m,int(stamp*10),stamp,pose)
    assert send(t,f,m,int(stamp*10)+5,stamp+.5,pose)


@pytest.mark.parametrize('side',['left','right','both','near_left','top','bottom'])
def test_first_cropped_detection_is_only_a_bearing(config,side):
    t,f,m=tracker(config)
    if side in ('left','both'):m[30:70,:100]=True
    if side in ('right','both'):m[30:70,100:]=True
    if side=='near_left':m[30:70,2:100]=True
    if side=='top':m[:40,60:140]=True
    if side=='bottom':m[60:,60:140]=True
    t.view_refresh_allowed_since_s=1.
    for seq in range(1,5):assert not send(t,f,m,seq,1.+seq*.3)
    assert t.fix is None and t.region is None and not t.complete_anchor
    assert t.latest_observation and not t.latest_observation['complete_view']
    assert t.geometry_revision==0 and t.association_diagnostics['reason']=='cropped_target_bearing_only'


def test_board_handle_filter_cannot_hide_original_boundary(config):
    t,f,m=tracker(config);t.category='board';m[40,0]=True
    t.view_refresh_allowed_since_s=1.
    assert not send(t,f,m,1,1.) and t.fix is None


def test_moving_complete_views_cannot_lock_a_metric_reference(config):
    t,f,m=tracker(config)
    for i in range(4):assert not send(t,f,m,i+1,1.+i*.3)
    assert t.fix is None and t.association_diagnostics['reason']=='complete_view_waiting_for_stop'


def test_two_distinct_stopped_complete_sources_commit_once(config):
    t,f,m=tracker(config);confirm(t,f,m)
    assert t.geometry_revision==1 and t.fix['time_s']==1.5
    assert t.association_diagnostics['confirmation_sequences']==[10,15]
    original=t.center().copy()
    for i in range(5):assert not send(t,f,m,20+i,2.+i*.1,pose=(.015,0,0))
    np.testing.assert_allclose(t.center(),original)
    assert t.fix['time_s']==1.5 and t.geometry_revision==1


def test_duplicate_source_and_pre_stop_source_do_not_confirm(config):
    t,f,m=tracker(config);t.view_refresh_allowed_since_s=1.
    assert not send(t,f,m,1,.9)
    assert not send(t,f,m,2,1.)
    assert not send(t,f,m,2,1.5)
    assert t.fix is None
    assert send(t,f,m,3,1.5)


def test_jittering_measurements_do_not_move_the_reference(config):
    t,f,m=tracker(config);confirm(t,f,m);old=t.center().copy()
    t.view_refresh_allowed_since_s=3.
    for i in range(6):assert not send(t,f,m,30+i,3.+i*.3,pose=(.1 if i%2 else .2,0,0))
    np.testing.assert_allclose(t.center(),old)


def test_actual_motion_resets_pending_stopped_pair(config):
    t,f,m=tracker(config);t.view_refresh_allowed_since_s=1.
    assert not send(t,f,m,1,1.)
    t.view_refresh_allowed_since_s=None
    assert not send(t,f,m,2,1.2)
    t.view_refresh_allowed_since_s=1.3
    assert not send(t,f,m,3,1.3)
    assert send(t,f,m,4,1.6)
    assert t.association_diagnostics['confirmation_sequences']==[3,4]


def test_reobserve_refreshes_region_and_latest_measurement_together(config):
    t,f,m=tracker(config);confirm(t,f,m);old=t.center().copy()
    confirm(t,f,m,3.,(.28,0,0))
    assert t.geometry_revision==2 and t.region_updates==1
    np.testing.assert_allclose(t.center(),t.latest_center())
    assert np.linalg.norm(t.center()-old)>.25 and t.region['time_s']==3.5


def test_verified_reference_still_rejects_a_different_instance(config):
    t,f,m=tracker(config);confirm(t,f,m)
    t.view_refresh_allowed_since_s=3.
    for i in range(5):assert not send(t,f,m,30+i,3.+i*.3,(.5,0,0))
    assert t.geometry_revision==1 and t.fix['time_s']==1.5
    assert t.rejections[-1]['reason']=='different_instance'


def test_legacy_cropped_center_does_not_veto_complete_reacquisition(config):
    t,f,m=tracker(config);legacy=TargetTrack(config,'sink',t.adapter,t.odometry)
    assert legacy.update_native(f,np.array([.5,0,0]),[dict(mask=m,score=.99)])
    t.fix=legacy.fix;t.fix['horizontal_complete']=False;t.source=legacy.source
    t.region=copy.deepcopy(legacy.source);t.region.update(time_s=1.,sequence=1,radius_m=.18)
    confirm(t,f,m,2.)
    assert t.fix['horizontal_complete'] and t.geometry_revision==1
    assert t.region['time_s']==2.5 and t.region_updates==1


def test_graph_correction_reexpresses_pending_source_before_comparison(config):
    t,f,m=tracker(config);t.view_refresh_allowed_since_s=1.
    assert not send(t,f,m,1,1.)
    t.odometry.source_pose=lambda a,p:np.asarray(p)+np.array([.3,.2,0.])
    assert t.update_native(SimpleNamespace(rgb=f.rgb,sequence=2,time_s=1.5),np.array([.3,.2,0.]),
        [dict(mask=m,score=.99)],anchor=0,source_pose=np.zeros(3))
    assert t.fix['time_s']==1.5


def test_confirmed_local_entry_cannot_be_retargeted(config):
    t,f,m=tracker(config);confirm(t,f,m);t.begin_local_reference(1.5)
    t.view_refresh_allowed_since_s=2.
    assert not send(t,f,m,20,2.,(.1,0,0))
    assert t.fix['time_s']==1.5


def test_new_profile_adds_no_numeric_tuning_knobs(config):
    assert SETTINGS==OLD_SETTINGS
    assert config['development']['stage2_navigation']['reverse_allowed'] is True
    assert config['robot']['obstacle_margin_m']==.04


def packet(**changes):
    p=dict(command_vw=[-.03,0.],method_revision=REVISION,policy_revision=REVISION,
        epoch='test',observation_time_s=1.,valid_for_s=.2,stage=2,lidar_used=False,oracle_used=False,
        all_early_brakes_certified=True,v4=dict(phase='transit',stage2_reverse=dict(active=True,path_length_m=.24)))
    p.update(changes);return p


def test_new_receiver_accepts_certified_short_reverse(config):
    assert V4Receiver(config,'test').offer(packet(),1.)


@pytest.mark.parametrize('kind',['uncertified','long','nan','inactive','stage1','stage3','fast','expired'])
def test_reverse_receiver_does_not_expand_other_authority(config,kind):
    p=packet();now=1.
    if kind=='uncertified':p['all_early_brakes_certified']=False
    if kind in ('long','nan'):p['v4']['stage2_reverse']['path_length_m']=1. if kind=='long' else float('nan')
    if kind=='inactive':p['v4']['stage2_reverse']['active']=False
    if kind in ('stage1','stage3'):p['stage']=int(kind[-1])
    if kind=='fast':p['command_vw'][0]=-.15
    if kind=='expired':now=2.
    assert not V4Receiver(config,'test').offer(p,now)


def test_reverse_route_reaches_endpoint_without_half_turn(policy):
    path=np.array([[0.,0.],[-.24,0.]])
    policy.transit_path=path;pose=np.zeros(3)
    for _ in range(400):
        command,done=policy._transit_command(pose,path,.06,endpoint_tolerance=.015)
        if done:break
        assert command[0]<0 and abs(command[1])<1e-8
        assert policy._reverse_command_allowed(command)
        pose=advance(pose,command,.1)
    assert done and np.linalg.norm(pose[:2]-path[-1])<=.015


def test_long_backwards_route_still_uses_forward_transit(policy):
    path=np.array([[0.,0.],[-1.,0.]])
    command,done=policy._transit_command(np.zeros(3),path,.06)
    assert command[0]==0 and abs(command[1])>0 and not policy._reverse_route


def test_route_replacement_revokes_reverse_scope(policy):
    path=np.array([[0.,0.],[-.24,0.]])
    policy.transit_path=path;command,_=policy._transit_command(np.zeros(3),path,.06)
    assert policy._reverse_command_allowed(command)
    policy.transit_path=path.copy()
    assert not policy._reverse_command_allowed(command)


def test_observation_retreat_still_obeys_native_gate(policy):
    path=np.array([[0.,0.],[-.24,0.]])
    policy.transit_path=path;policy.transit_role='view_retreat'
    policy.grid.time=1.;policy.grid.current_pose=np.zeros(3)
    policy._refresh_circle=lambda:SimpleNamespace(clear=lambda p:True)
    policy.odometry.stationary_rotation=False
    calls=[];policy._gate=lambda p,c:calls.append(c.copy()) or False
    result=policy._follow_view_retreat(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True)
    assert calls and calls[0][0]<0 and not result.any()
    assert policy.status=='v18_view_retreat_motion_rejected'


def test_reverse_translation_requires_current_localization_handover(policy):
    policy.transit_path=np.array([[0.,0.],[-.24,0.]]);policy.transit_role='view_retreat'
    policy._refresh_circle=lambda:SimpleNamespace(clear=lambda p:True)
    policy.odometry.stationary_rotation=True;policy.odometry.translation_handover_ready=lambda f:False
    policy._gate=lambda *a:pytest.fail('Localization must precede motion certification')
    assert not policy._follow_view_retreat(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True).any()


def test_geometry_commit_releases_plan_edge_and_view_atomically(policy,monkeypatch):
    from rgbd_v4.policy import TargetCenteredPolicy
    t,f,m=tracker(policy.config);policy.target=t;confirm(t,f,m)
    policy.committed_staging=dict(plan_id=5)
    policy.view_correction=dict(point=[1.,2.]);policy.staging_orientation=dict(observe_since_s=1.)
    policy.transit_path=np.array([[0,0],[.5,0]]);policy.transit_role='target'
    oldedge=policy.edge;policy.recovery.attempts=2
    policy.recovery.pending=dict(reason='old_geometry',time_s=1.)
    policy.reobserve=dict(yaw=1.,started_s=1.)
    monkeypatch.setattr(TargetCenteredPolicy,'update_semantics',lambda *a:None)
    monkeypatch.setattr('rgbd_v4.edge_reference.EdgeReference.update',lambda *a:None)
    policy.update_semantics(SimpleNamespace(time_s=1.6),np.zeros(3))
    assert policy.edge is not oldedge and policy.edge.current() is None
    assert policy.committed_staging is None and policy.transit_path is None
    assert policy.view_correction is None and policy.staging_orientation is None
    assert policy.recovery.attempts==2 and policy.transit_brake_pending
    assert policy.recovery.pending is None and policy.reobserve is None
    assert policy.geometry_events[-1]['source_time_s']==1.5


def test_new_goal_discards_old_target_and_reverse_state(policy):
    policy._reverse_route=True;policy._view_action=dict(yaw=1.)
    policy.reset_goal_observation('board')
    assert isinstance(policy.target,ViewRegionTrack) and policy.target.fix is None
    assert not policy._reverse_route and policy._view_action is None


@pytest.mark.parametrize('change',['none','rear_obstacle','unknown','expired','dirty'])
def test_signed_native_lease_uses_longterm_map_and_current_vetoes(policy,change):
    g=policy.grid;g.time=100.;g.stable_free_at.fill(10.)
    g.local_free_at.fill(-np.inf);g.occupied.fill(False)
    g.current_pose=np.zeros(3);g.revision+=1;policy.checker.anchor=None
    path=np.array([[0.,0.],[-.24,0.]])
    policy.transit_path=path
    command,_=policy._transit_command(np.zeros(3),path,.06)
    assert command[0]<0 and policy._gate(np.zeros(3),command)
    ij=g.cells(np.array([[-.36,0.]]))[0];q=(ij[0],ij[1],0)
    if change=='rear_obstacle':g.occupied[q]=True
    elif change=='unknown':g.stable_free_at[q]=-np.inf
    elif change=='expired':g.time+=policy.op['longterm_map_age_s']
    elif change=='dirty':g.dirty_mask[q]=True
    g.revision+=1
    assert policy._gate(np.zeros(3),command)==(change=='none')


def test_native_factory_selects_new_policy_and_original_receiver(config):
    path=Path(module.__file__).parents[1]/'scripts/run_femto_nav3d_native.py'
    tree=ast.parse(path.read_text())
    run=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='run')
    setup=next(n for n in ast.walk(run) if isinstance(n,ast.If) and
        isinstance(n.test,ast.Call) and ast.unparse(n.test)=="config['development']['stage2_navigation'].get('v4', {}).get('enabled')")
    namespace=dict(config=config)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[setup],type_ignores=[])),str(path),'exec'),namespace)
    assert namespace['FemtoPolicy'] is ViewRefreshPolicy and namespace['FemtoReceiver'] is V4Receiver
