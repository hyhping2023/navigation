"""Basin control has fresh identity, stable route anchors and no front veto."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.basin_policy import BasinPolicy,NoBasinEdge
from rgbd_v4.basin_track import BasinTrack
from rgbd_v4.associated_surface import AssociatedSurfaceEdge
from test_v4_target_centered import setup_track

@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.basin_policy as m
    return load_nav3d(Path(m.__file__).parents[1]/'config/femto_depth_v4_target_centered_v29.json')

@pytest.fixture
def policy(config):
    p=BasinPolicy(config,'sink');yield p;p.shutdown()

def track_input(config):
    old,frame,mask=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    return BasinTrack(config,'sink',old.adapter,old.odometry),frame,mask

def send(t,f,m,seq,stamp):
    f.sequence=seq;f.time_s=stamp
    return t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])

def bootstrap(t,f,m):
    t.view_refresh_allowed_since_s=1.
    assert not send(t,f,m,10,1.)
    assert send(t,f,m,15,1.5)

def test_sink_uses_basin_prompt_without_parts(config):
    e=config['development']['stage2_navigation']['semantic_experiment']
    assert e['target_prompts']['sink']==['black container'] and 'sink_parts' not in e

def test_first_sink_requires_observation_but_board_is_unchanged(config,policy):
    assert policy.transfer_required and isinstance(policy.target,BasinTrack) and isinstance(policy.edge,NoBasinEdge)
    board=BasinPolicy(config,'board')
    try:assert not board.transfer_required and isinstance(board.edge,AssociatedSurfaceEdge)
    finally:board.shutdown()

def test_current_identity_updates_without_moving_route_anchor(config):
    t,f,m=track_input(config);bootstrap(t,f,m)
    anchor=copy.deepcopy(t.region);fixed=t.fix['sequence']
    t.view_refresh_allowed_since_s=None
    assert not send(t,f,m,30,3.)
    assert t.fix['sequence']==fixed and t.identity_seen_s==3. and t.aim_fix['sequence']==30
    np.testing.assert_array_equal(t.region['point'],anchor['point'])
    assert t.live(np.zeros(3),3.)['valid']

@pytest.mark.parametrize('side',['left','right','top','bottom'])
def test_partial_identity_keeps_original_complete_center(config,side):
    t,f,m=track_input(config);bootstrap(t,f,m)
    before=t.aim_source['point'].copy();stamp=t.aim_fix['time_s'];region=t.region['point'].copy()
    cropped=m.copy()
    if side=='left':cropped[30:70,:80]=True
    if side=='right':cropped[30:70,120:]=True
    if side=='top':cropped[:30,80:120]=True
    if side=='bottom':cropped[70:,80:120]=True
    t.view_refresh_allowed_since_s=None
    assert not send(t,f,cropped,30,3.)
    assert t.identity_seen_s==3. and t.identity_measurement['partial']
    assert t.aim_fix['time_s']==stamp
    np.testing.assert_array_equal(t.aim_source['point'],before);np.testing.assert_array_equal(t.region['point'],region)
    live=t.live(np.zeros(3),3.)
    assert live['valid'] and live['identity_age_s']==0 and live['source_age_s']==1.5
    assert not live['geometry_timestamp_restamped']

def test_empty_rgb_detection_does_not_refresh_identity(config):
    t,f,m=track_input(config);bootstrap(t,f,m)
    f.sequence=40;f.time_s=4.;t.update_native(f,np.zeros(3),[])
    assert t.identity_seen_s==1.5 and not t.live(np.zeros(3),4.)['valid']

def test_other_instance_cannot_refresh_identity(config):
    t,f,m=track_input(config);bootstrap(t,f,m)
    f.sequence=40;f.time_s=4.
    assert not t.update_native(f,np.array([1.,0.,0.]),[dict(mask=m,score=.99)])
    assert t.identity_seen_s==1.5 and not t.identity_measurement['valid']

def test_one_frame_does_not_bootstrap_formal_goal(config):
    t,f,m=track_input(config);t.view_refresh_allowed_since_s=1.
    send(t,f,m,10,1.)
    assert t.fix is None and t.region is None

def test_missing_depth_cannot_bootstrap_goal(config):
    old,f,m=setup_track(config,np.tile([1.,0.,.8],(10,1)))
    t=BasinTrack(config,'sink',old.adapter,old.odometry);t.view_refresh_allowed_since_s=1.
    send(t,f,m,10,1.);send(t,f,m,15,1.5)
    assert t.fix is None and t.identity_seen_s is None

def setup_align(p,monkeypatch,source_age=.1,identity_valid=True,distance=.4,associated=True,error=0.):
    import rgbd_v4.approach as a
    target=dict(valid=identity_valid,horizontal_complete=True,source_age_s=source_age,identity_age_s=.1,
        source_time_s=2.-source_age,source_sequence=20,center_error=error,centering_yaw_error_rad=error,
        pixel=[100,50],point_base=[1.,0.,.8])
    p.target=SimpleNamespace(live=lambda *a:copy.deepcopy(target))
    monkeypatch.setattr(a,'measured_gap',lambda *a:dict(valid=True,associated_with_target=associated,front_gap_m=distance))
    p.stage=3;p.phase='entry';p.current_applied=np.zeros(2)
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,q:np.asarray(q),stationary_rotation=False,
        navigation_pivot_diagnostic={'enabled':True})
    checks=[];p._gate=lambda pose,command:checks.append(command.copy()) or True
    p._waiting_for_pivot_reference=lambda c:False
    p.local_edge=SimpleNamespace(ready=lambda *a:pytest.fail('No front readiness for basin'))
    return target,checks

def test_depth_supported_approach_has_no_front_readiness_veto(policy,monkeypatch):
    target,checks=setup_align(policy,monkeypatch)
    command=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert command[0]>0 and len(checks)==1 and not policy.terminal

def test_actual_native_rejection_still_returns_zero(policy,monkeypatch):
    setup_align(policy,monkeypatch);policy._gate=lambda *a:False
    command=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert not command.any() and not policy.terminal and policy.accept_closest_clear

def test_unrelated_obstacle_cannot_authorize_approach(policy,monkeypatch):
    setup_align(policy,monkeypatch,associated=False)
    assert not policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True).any()
    assert not policy.arrival_result['eligible']

def test_expired_identity_stops_even_if_old_geometry_exists(policy,monkeypatch):
    setup_align(policy,monkeypatch,identity_valid=False)
    assert not policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True).any()

def test_partial_current_identity_can_approach_without_restamping(policy,monkeypatch):
    target,_=setup_align(policy,monkeypatch,source_age=2.)
    command=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert command[0]>0 and target['source_time_s']==0. and not policy.arrival_result['eligible']

def test_approach_waits_for_real_translation_localization(policy,monkeypatch):
    setup_align(policy,monkeypatch);policy.odometry.stationary_rotation=True
    policy.odometry.translation_handover_ready=lambda f:False
    assert not policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True).any()

def test_arrival_requires_stopped_duration_and_two_real_sources(policy,monkeypatch):
    target,_=setup_align(policy,monkeypatch,distance=.2)
    assert not policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True).any()
    assert not policy.terminal
    target['source_sequence']=25;target['source_time_s']=2.4
    policy._align(SimpleNamespace(time_s=2.6,sequence=26),np.zeros(3),True)
    assert policy.terminal and policy.status=='arrived_rgbd_confirmed'
    actual,_=policy.dock_plan.current(policy.odometry)
    assert len(actual)>=2 and np.allclose(actual,np.zeros_like(actual))

def test_checkpoint_handover_does_not_wait_for_front(policy):
    policy.transfer_state='observe';policy.transfer_observe_since=1.
    policy.target=SimpleNamespace(association_diagnostics=dict(reason='stopped_complete_pair_committed',
        confirmation_times_s=[1.2,1.7],confirmation_sequences=[12,17]),
        fix=dict(time_s=1.7,sequence=17),source=dict(point=np.array([1.,0.,.8])),region_updates=0,geometry_revision=0,
        center=lambda:np.array([1.,0.,.8]))
    policy._invalidate_plans=lambda *a:None
    policy._update_transfer_observation(SimpleNamespace(time_s=1.8,sequence=18),np.zeros(3),True)
    assert not policy.transfer_required and policy.transfer_state=='complete' and policy.edge.current() is None

def test_near_side_candidates_never_go_behind_basin(policy):
    offsets=policy._near_side_offsets();assert offsets[0]==0 and max(abs(x) for x in offsets)<=math.pi/2

def test_inside_acceptance_window_still_approaches_desired_gap(policy,monkeypatch):
    setup_align(policy,monkeypatch,distance=.26)
    command=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert command[0]>0 and not policy.terminal and policy.confirmation.since is None

def test_too_close_returns_to_stage2_with_reverse_capability(policy,monkeypatch):
    setup_align(policy,monkeypatch,distance=.14)
    command=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert not command.any() and policy.stage==2 and policy.phase=='transit'
