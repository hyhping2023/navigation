"""Regress the observed view-gate versus 7 cm lateral staging conflict."""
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
    config=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v7.json')
    p=OperablePolicy(config,'sink');p.stage=2;p.phase='transit';p.current_applied=np.zeros(2)
    p.grid.time=10.;p.grid.current_pose=np.zeros(3)
    p.travel_history.record=lambda *a:None;p.atlas.visited=lambda *a:None
    p._waiting_for_pivot_reference=lambda *a:False;p._gate=lambda *a:True
    p._refresh_circle=lambda:SimpleNamespace(clear=lambda *a:True)
    p._reserved_lease=lambda *a:True
    monkeypatch.setattr(module,'margin',lambda *a:1.)
    p.target.fix=dict(time_s=0.,sequence=0);p.target.region={};p.target.identity_seen_s=0.
    p.target.center=lambda:np.array([.65,0.,.8])
    p.target.live=lambda *a:dict(valid=False,bearing_rad=1.2)
    p.edge.current=lambda:dict(yaw=0.,confirmations=2,time_s=2.)
    p.edge_diagnostic=dict(valid=False,yaw_error_rad=0.,confirmations=2)
    yield p
    p.shutdown()

def frame(t=10.):return SimpleNamespace(time_s=t,sequence=int(t*10))

def test_profile_keeps_body_and_original_collision_margin(policy):
    assert policy.config['robot']['obstacle_margin_m']==.04
    assert policy.radius==pytest.approx(.43777456082417926)
    assert policy.v4['maximum_local_entry_m']==.35

def test_short_lateral_staging_can_temporarily_leave_target_view(policy):
    policy.transit_path=np.array([[0.,0.],[0.,.07]])
    policy.transit_role='target'
    cmd=policy._travel(frame(),np.zeros(3),True)
    assert cmd[1]>0 and policy.recovery.pending is None and not policy.recovery.failed

def test_reached_staging_requests_orientation_before_new_route(policy):
    policy.transit_path=np.array([[0.,0.],[0.,.07]])
    policy.transit_role='target'
    cmd=policy._travel(frame(),np.array([0.,.07,1.]),True)
    assert not cmd.any() and policy.staging_orientation is not None and policy.stage==2
    cmd=policy._travel(frame(10.1),np.array([0.,.07,1.]),True)
    assert cmd[0]==0 and cmd[1]<0

def test_old_map_edge_can_aim_sensor_without_freshening_source(policy):
    edge=dict(yaw=0.,confirmations=2,time_s=2.)
    policy.edge.current=lambda:edge
    policy.staging_orientation=dict(started_s=10.,observe_since_s=None)
    cmd=policy._orient_staging(frame(),np.array([0.,0.,1.]),True)
    assert cmd[1]<0 and edge['time_s']==2. and policy.stage==2

def test_orientation_follows_reanchored_reference_not_cached_heading(policy):
    policy.edge.current=lambda:dict(yaw=1.,confirmations=2,time_s=2.)
    policy.staging_orientation=dict(started_s=10.,observe_since_s=None,target_yaw_rad=-1.)
    assert policy._orient_staging(frame(),np.zeros(3),True)[1]>0

def test_identity_must_be_observed_after_stopped_alignment(policy):
    policy.staging_orientation=dict(started_s=10.,observe_since_s=None)
    policy.target.live=lambda *a:dict(valid=True)
    policy.target.identity_seen_s=9.9
    assert not policy._orient_staging(frame(),np.zeros(3),True).any() and policy.stage==2
    policy.target.identity_seen_s=10.1
    assert not policy._orient_staging(frame(10.2),np.zeros(3),True).any() and policy.stage==3

def test_staging_observation_wait_has_one_bounded_deadline(policy):
    policy.staging_orientation=dict(started_s=10.,observe_since_s=10.)
    policy._orient_staging(frame(13.),np.zeros(3),True)
    assert policy.staging_orientation is None and policy.view_reposition_required
    assert policy.recovery.pending is not None

def test_map_heading_alone_never_authorizes_entry_without_current_depth(policy,monkeypatch):
    policy.stage=3;policy.phase='entry_turn';policy.target.live=lambda *a:dict(valid=True,center_error=0.)
    monkeypatch.setattr(module,'measured_gap',lambda *a:dict(valid=False))
    policy._local_hold=lambda *a:np.zeros(2)
    assert not policy._align(frame(),np.zeros(3),True).any()
    assert not policy.entry_committed

def test_orientation_command_still_requires_original_motion_gate(policy):
    policy.staging_orientation=dict(started_s=10.,observe_since_s=None)
    policy._gate=lambda *a:False
    cmd=policy._orient_staging(frame(),np.array([0.,0.,1.]),True)
    assert not cmd.any() and policy.staging_orientation is None
    assert policy.recovery.pending is not None
