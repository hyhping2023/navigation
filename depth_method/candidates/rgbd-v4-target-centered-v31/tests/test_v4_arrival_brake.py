"""Approach -> brake -> settle -> confirm, including centre/heading conflicts."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.operable import OperablePolicy
import rgbd_v4.operable as module

@pytest.fixture
def policy(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    config=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v9.json')
    p=OperablePolicy(config,'board');p.stage=3;p.phase='entry';p.current_applied=np.zeros(2)
    p.target.region={};p.target.fix=dict(time_s=9.,sequence=90)
    p.target.live=lambda *a:dict(valid=True,center_error=.01,centering_yaw_error_rad=0.)
    p.edge_diagnostic=dict(valid=True,yaw_error_rad=0.,confirmations=2)
    p.edge.current=lambda:dict(confirmations=2)
    p._waiting_for_pivot_reference=lambda *a:False;p._gate=lambda *a:True
    p.entry_history.records=[dict(anchor=0,pose=[0.,0.,0.],time_s=9.,sequence=90)]
    p.entry_history.record=lambda *a:None
    monkeypatch.setattr(module,'measured_gap',lambda frame,*a:dict(valid=True,associated_with_target=True,
        front_gap_m=.22,source_time_s=frame.time_s))
    yield p
    p.shutdown()

def frame(t):return SimpleNamespace(time_s=t,sequence=round(t*10))

def test_eligible_moving_approach_requests_zero_before_confirmation(policy):
    policy.current_applied=np.array([.003,0.])
    cmd=policy._align(frame(10.),np.zeros(3),False)
    assert not cmd.any() and policy.status=='v4_brake_at_operation_window'
    assert policy.local_confirmation_since is None and not policy.terminal

def test_zero_requested_does_not_replace_measured_settling(policy):
    for t in np.arange(10.,11.,.1):
        assert not policy._align(frame(float(t)),np.zeros(3),False).any()
    assert not policy.terminal and policy.local_confirmation_since is None

def test_arrival_after_braking_needs_half_second_and_distinct_sources(policy):
    policy._align(frame(10.),np.zeros(3),False)
    policy._align(frame(10.2),np.zeros(3),True)
    policy._align(frame(10.6),np.zeros(3),True)
    assert not policy.terminal
    policy._align(frame(10.8),np.zeros(3),True)
    assert policy.terminal and policy.status=='arrived_rgbd_confirmed'
    assert len(policy.confirmation.sources)>=2 and policy.dock_plan.records

def test_image_outside_five_percent_can_only_turn_inside_front_window(policy):
    policy.target.live=lambda pose,t:dict(valid=True,center_error=.077 if pose[2]<.02 else .02,
        centering_yaw_error_rad=.13)
    cmd=policy._align(frame(10.),np.zeros(3),True)
    assert cmd[0]==0 and 0<cmd[1]<=.08 and not policy.terminal
    assert abs(policy.visual_control_diagnostic['predicted_front_error_rad'])<=policy.op['arrival_yaw_rad']

def test_incompatible_windows_or_blocked_turn_never_creep_forward(policy):
    policy.target.live=lambda pose,t:dict(valid=True,center_error=.077,centering_yaw_error_rad=.13)
    policy._local_hold=lambda *a:np.zeros(2)
    assert not policy._align(frame(10.),np.zeros(3),True).any()
    policy.target.live=lambda pose,t:dict(valid=True,center_error=.077 if pose[2]<.02 else .02,
        centering_yaw_error_rad=.13)
    policy._gate=lambda *a:False
    assert not policy._align(frame(10.1),np.zeros(3),True).any() and not policy.terminal

def test_local_target_reference_preserves_semantic_clock_and_unlocks(policy):
    from test_v4_target_centered import setup_track
    from rgbd_v4.task_region import RegionTrack
    t,f,m=setup_track(policy.config,np.tile([1.,0.,.8],(100,1)))
    r=RegionTrack(policy.config,'board',t.adapter,t.odometry)
    assert r.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    source=r.fix['time_s'];point=r.source['point'].copy();r.begin_local_reference(1.2)
    f.sequence=2;f.time_s=3.5
    assert not r.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    assert r.fix['time_s']==source and np.array_equal(r.source['point'],point)
    assert r.local_reference['source_time_s']==source
    r.end_local_reference()
    assert r.update_native(f,np.zeros(3),[dict(mask=m,score=.99)]) and r.fix['time_s']==3.5

def test_old_semantic_time_can_support_bounded_entry_only_with_current_depth(policy):
    policy.target.local_reference=dict(started_s=10.,source_time_s=9.,sequence=90)
    policy.target.live=lambda *a:dict(valid=False,pixel=[640.,360.],center_error=.01,
        source_time_s=9.,source_age_s=3.,centering_yaw_error_rad=0.)
    cmd=policy._align(frame(12.),np.zeros(3),False)
    assert not cmd.any() and policy.status=='v4_brake_at_operation_window'
    assert policy.live_target['source_time_s']==9. and policy.live_target['semantic_time_restamped'] is False

def test_entry_reference_expiry_or_missing_depth_does_not_authorize_motion(policy,monkeypatch):
    policy.target.local_reference=dict(started_s=10.,source_time_s=9.,sequence=90)
    policy.target.live=lambda *a:dict(valid=False,pixel=[640.,360.],center_error=.01,
        source_time_s=9.,source_age_s=30.,centering_yaw_error_rad=0.)
    policy._local_hold=lambda *a:np.zeros(2)
    assert not policy._align(frame(35.),np.zeros(3),True).any() and not policy.arrival_result['identity_current']
    monkeypatch.setattr(module,'measured_gap',lambda *a:dict(valid=False))
    assert not policy._align(frame(12.),np.zeros(3),True).any() and not policy.arrival_result['identity_current']
