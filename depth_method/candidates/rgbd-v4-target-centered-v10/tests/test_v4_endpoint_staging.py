"""Final-view centering, fixed front reference and non-geometric replanning."""
from pathlib import Path
from types import SimpleNamespace
import math,sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.operable import OperablePolicy
from rgbd_v4.edge_reference import EdgeReference
from rgbd_v4.endpoint_staging import centered_lateral,optical_point
import rgbd_v4.operable as module

@pytest.fixture
def policy(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    c=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v8.json')
    p=OperablePolicy(c,'sink');p.stage=2;p.phase='transit';p.current_applied=np.zeros(2)
    p.grid.time=10.;p.grid.current_pose=np.zeros(3);p.grid.request_focus=lambda *a:None
    p.travel_history.record=lambda *a:None;p.entry_history.record=lambda *a:None
    p._waiting_for_pivot_reference=lambda *a:False;p._gate=lambda *a:True
    p.target.region={};p.target.fix=dict(time_s=10.,sequence=100,horizontal_complete=True)
    p.target.identity_seen_s=10.;p.target.center=lambda:np.array([1.2,.13,.85])
    p.target.latest_center=p.target.center
    edge=dict(point=np.array([1.,0.]),normal=np.array([-1.,0.]),tangent=np.array([0.,-1.]),yaw=0.,confirmations=2,time_s=2.)
    p.edge.current=lambda:edge;p.edge_diagnostic=dict(edge,valid=True,yaw_error_rad=.04)
    p._refresh_circle=lambda:SimpleNamespace(clear=lambda *a:True,plan=lambda pose,point:np.array([pose[:2],point]))
    p._planning_circle=p._refresh_circle
    monkeypatch.setattr(module,'margin',lambda *a:1.)
    yield p
    p.shutdown()

@pytest.mark.parametrize('yaw',[-1.,0.,1.2])
def test_final_camera_centre_solver_includes_mount_and_heading(yaw):
    # Camera optical x = -body y + 5 cm lateral mount, optical z = body x.
    m=np.eye(4);m[:3,:3]=[[0,-1,0],[0,0,-1],[1,0,0]];m[0,3]=.05
    point=np.array([2.,.3,.85]);xy=np.array([0.,0.]);tangent=np.array([-math.sin(yaw),math.cos(yaw)])
    offset=centered_lateral(point,xy,yaw,tangent,m)
    assert abs(optical_point(point,xy+tangent*offset,yaw,m)[0])<1e-10

def test_degenerate_camera_cannot_invent_a_centring_solution():
    with pytest.raises(ValueError):centered_lateral([1,0,.8],[0,0],0,[0,1],np.eye(4))

def test_first_trusted_edge_is_not_refitted_or_restamped(policy):
    e=EdgeReference(policy.config,SimpleNamespace(project=lambda *a:pytest.fail('locked edge refitted')),
        SimpleNamespace(source_pose=lambda a,p:p,anchor_id=0))
    e.confirmations=2;e.record=dict(anchor=0,pose=np.zeros(3),point=np.array([1.,0.]),normal=np.array([-1.,0.]),
        yaw=0.,span_m=.7,residual_m=.004,time_s=2.,sequence=20,height_m=.85)
    e.update(SimpleNamespace(sequence=100,time_s=10.),np.zeros(3),[1.2,0,.85])
    assert e.current()['time_s']==2. and e.confirmations==2 and not e.last['valid']
    e.slam.source_pose=lambda a,p:np.asarray(p)+[.1,0,.2]
    assert e.current()['yaw']==pytest.approx(.2) and e.current()['time_s']==2.

def test_endpoint_staging_allows_small_useful_lateral_correction(policy):
    policy.view_reposition_required=True
    pose=np.array([.3225,.14,0.])
    assert policy._select_dock(SimpleNamespace(time_s=10.),pose)
    assert np.linalg.norm(policy.transit_path[-1]-pose[:2])<.12
    assert policy.staging_region['predicted_final_center_error']<1e-8

def test_entry_is_not_committed_if_final_view_will_leave_task_window(policy,monkeypatch):
    policy.stage=3;policy.phase='entry_turn';policy.edge_diagnostic['yaw_error_rad']=0.
    policy.target.live=lambda pose,t:dict(valid=True,center_error=.08 if pose[0]>.05 else .0)
    monkeypatch.setattr(module,'measured_gap',lambda *a:dict(valid=True,associated_with_target=True,front_gap_m=.30))
    cmd=policy._align(SimpleNamespace(sequence=100,time_s=10.),np.zeros(3),True)
    assert not cmd.any() and not policy.entry_committed and policy.stage==2

def test_committed_straight_entry_does_not_chase_an_acceptable_heading(policy,monkeypatch):
    policy.stage=3;policy.phase='entry';policy.target.live=lambda *a:dict(valid=True,center_error=.01)
    monkeypatch.setattr(module,'measured_gap',lambda *a:dict(valid=True,associated_with_target=True,front_gap_m=.26))
    cmd=policy._align(SimpleNamespace(sequence=100,time_s=10.),np.zeros(3),False)
    assert cmd[0]>0 and cmd[1]==0.

def test_small_route_deviation_brakes_and_reconnects_without_blacklisting(policy):
    policy.target.fix=None;policy.transit_path=np.array([[0.,0.],[1.,0.]])
    policy.transit_role='exploration'
    cmd=policy._travel(SimpleNamespace(sequence=100,time_s=10.),np.array([0.,.06,0.]),True)
    assert not cmd.any() and policy.transit_path is None and policy.transit_brake_pending
    assert not policy.recovery.failed and policy.recovery.pending is None

def test_actual_circle_block_still_requires_bounded_safety_recovery(policy):
    policy._refresh_circle=lambda:SimpleNamespace(clear=lambda *a:False)
    cmd=policy._travel(SimpleNamespace(sequence=100,time_s=10.),np.zeros(3),True)
    assert not cmd.any() and policy.recovery.pending is not None

def test_partial_identity_cannot_substitute_for_new_local_image_centre(policy):
    policy.target.live=lambda *a:dict(valid=True)
    policy.staging_orientation=dict(started_s=10.,observe_since_s=10.)
    policy.target.fix['time_s']=9.;policy.target.identity_seen_s=10.1
    assert not policy._orient_staging(SimpleNamespace(sequence=102,time_s=10.2),np.zeros(3),True).any()
    assert policy.stage==2
    policy.target.fix['time_s']=10.3;policy.target.identity_seen_s=10.3
    policy._orient_staging(SimpleNamespace(sequence=104,time_s=10.4),np.zeros(3),True)
    assert policy.stage==3

def test_crop_at_staging_widens_view_instead_of_spending_safety_recoveries(policy):
    policy.target.live=lambda *a:dict(valid=True)
    policy.target.fix['time_s']=9.;policy.target.identity_seen_s=12.9
    policy.staging_orientation=dict(started_s=10.,observe_since_s=10.)
    policy._orient_staging(SimpleNamespace(sequence=130,time_s=13.),np.zeros(3),True)
    assert policy.staging_gap_floor==pytest.approx(.45) and policy.stage==2
    assert policy.staging_orientation is None and policy.recovery.pending is None
