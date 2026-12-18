from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.basin_pose_policy import BasinPosePolicy


@pytest.fixture
def policy(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.basin_pose_policy as module
    cfg=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v31.json')
    p=BasinPosePolicy(cfg,'sink');yield p;p.shutdown()


def setup_travel(p,monkeypatch,reached):
    import rgbd_v4.approach as approach
    import rgbd_v4.basin_pose_policy as module
    p.stage=2;p.phase='transit';p.transfer_required=False;p.transit_brake_pending=False
    p.current_applied=np.zeros(2);p.basin_orientation_source={'yaw':0.};p.basin_staging_reached=reached
    p.travel_history=SimpleNamespace(record=lambda *a:None)
    p._refresh_circle=lambda:SimpleNamespace(clear=lambda *a:True)
    p._target_available=lambda *a:True
    p.target=SimpleNamespace(fix={'sequence':10},live=lambda *a:dict(valid=True))
    monkeypatch.setattr(approach,'measured_gap',lambda *a:dict(valid=True,associated_with_target=True,front_gap_m=.5))
    monkeypatch.setattr(module,'margin',lambda *a:.3)
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:p,stationary_rotation=False)
    def select(*args):p.transit_path=np.array([[0.,0.],[.4,0.]]);return True
    p._select_dock=select;p._transit_command=lambda *a,**k:(np.array([.03,0.]),False)
    p._gate=lambda *a:True;p._waiting_for_pivot_reference=lambda *a:False


def test_current_image_and_depth_do_not_skip_selected_parking_pose(policy,monkeypatch):
    setup_travel(policy,monkeypatch,False)
    command=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert policy.stage==2 and command[0]>0


def test_stopped_completed_parking_pose_hands_to_final_servo(policy,monkeypatch):
    setup_travel(policy,monkeypatch,True)
    command=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert policy.stage==3 and policy.phase=='entry' and not command.any()


def test_orientation_uses_original_graph_anchor_and_timestamp(policy):
    source=dict(anchor=4,pose=np.array([1.,2.,.2]),yaw=.25,time_s=2.,sequence=20)
    policy.basin_orientation_source=source
    policy.odometry=SimpleNamespace(source_pose=lambda a,p:np.array([1.,2.,.5]))
    assert abs(policy._basin_parking_heading()-.75)<1e-9
    assert source['time_s']==2. and source['sequence']==20


def test_missing_optional_plane_preserves_radial_fallback(policy):
    policy.target.surface_source=dict(points=np.ones((10,3)),anchor=0,pose=np.zeros(3),time_s=2.,sequence=20)
    policy._observe_basin_orientation(SimpleNamespace(time_s=2.1,sequence=21),np.zeros(3))
    assert policy.basin_orientation_source is None
    assert policy._basin_parking_heading() is None


def test_too_close_pose_can_select_short_backward_parking_route(policy):
    policy.target=SimpleNamespace(center=lambda:np.array([.4,0.,.8]))
    policy.basin_orientation_source=dict(anchor=0,pose=np.zeros(3),yaw=0.,time_s=2.,sequence=20)
    policy.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:p)
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda q:True,
        plan=lambda p,q:np.array([p[:2],q]))
    assert policy._select_dock(SimpleNamespace(time_s=2.1,sequence=21),np.zeros(3))
    assert policy.transit_path[-1,0]<0 and np.linalg.norm(np.diff(policy.transit_path,axis=0))<=.35
