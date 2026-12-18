import copy,math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.basin_parked_policy import BasinParkedArrivalPolicy
from rgbd_v4.basin_mission_track import BasinMissionTrack
from test_v4_basin_observation import setup_align,bootstrap,send
from test_v4_target_centered import setup_track


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.basin_parked_policy as module
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v33.json')


@pytest.fixture
def policy(config):
    p=BasinParkedArrivalPolicy(config,'sink');yield p;p.shutdown()


def setup_facing(p,monkeypatch,visible=False):
    import rgbd_v4.approach as approach
    p.stage=2;p.phase='transit';p.transfer_required=False;p.current_applied=np.zeros(2)
    p.basin_orientation_source={'yaw':0.};p.basin_staging_reached=True
    p.travel_history=SimpleNamespace(record=lambda *a:None)
    p._refresh_circle=lambda:SimpleNamespace(clear=lambda *a:True)
    p._target_available=lambda *a:True
    p.target=SimpleNamespace(fix={'sequence':10},center=lambda:np.array([.7,0.,.8]),
        live=lambda *a:dict(valid=visible))
    monkeypatch.setattr(approach,'measured_gap',lambda *a:dict(valid=visible,associated_with_target=visible,front_gap_m=.3))
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:p,stationary_rotation=False)
    p._waiting_for_pivot_reference=lambda *a:False
    calls=[];p._gate=lambda pose,command:calls.append(command.copy()) or True
    return calls


def test_parked_target_outside_rgb_is_faced_before_final_servo(policy,monkeypatch):
    calls=setup_facing(policy,monkeypatch)
    command=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.array([0.,0.,-math.pi/2]),True)
    assert policy.stage==2 and command[0]==0 and command[1]>0 and len(calls)==1


def test_linear_motion_brakes_before_parked_target_turn(policy,monkeypatch):
    calls=setup_facing(policy,monkeypatch);policy.current_applied=np.array([.03,0.])
    command=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.array([0.,0.,-math.pi/2]),False)
    assert not command.any() and not calls


def test_parked_target_turn_still_requires_native_body_certificate(policy,monkeypatch):
    setup_facing(policy,monkeypatch);policy._gate=lambda *a:False
    command=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.array([0.,0.,-math.pi/2]),True)
    assert not command.any() and policy.stage==2


def test_facing_and_stopped_parking_pose_can_handover(policy,monkeypatch):
    setup_facing(policy,monkeypatch,visible=True)
    command=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert not command.any() and policy.stage==3


def mission_input(config):
    old,f,m=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    t=BasinMissionTrack(config,'sink',old.adapter,old.odometry);bootstrap(t,f,m)
    cropped=m.copy();cropped[30:70,:80]=True
    return t,f,cropped


def test_current_partial_identity_retains_reference_beyond_old_entry_window(config):
    t,f,m=mission_input(config);stamp=t.aim_fix['time_s'];point=t.aim_source['point'].copy()
    t.view_refresh_allowed_since_s=None;send(t,f,m,400,40.)
    live=t.live(np.zeros(3),40.)
    assert live['valid'] and live['source_age_s']>24 and live['identity_age_s']==0.
    assert t.aim_fix['time_s']==stamp and not live['geometry_timestamp_restamped']
    np.testing.assert_array_equal(t.aim_source['point'],point)


def test_mission_geometry_expiry_is_not_renewed_by_current_partial_identity(config):
    t,f,m=mission_input(config);end=t.p['transit_memory_s']+2.
    t.view_refresh_allowed_since_s=None;send(t,f,m,int(end*10),end)
    assert not t.live(np.zeros(3),end)['valid']


def test_mission_memory_still_requires_current_identity(config):
    t,f,m=mission_input(config);t.view_refresh_allowed_since_s=None;send(t,f,m,400,40.)
    assert not t.live(np.zeros(3),41.1)['valid']


def test_final_servo_uses_same_mission_reference_without_restamping(policy,monkeypatch):
    live,_=setup_align(policy,monkeypatch,source_age=35.,distance=.2)
    live.update(source_sequence=1000,source_time_s=100.,identity_source_sequence=1350,
        identity_age_s=.1,current_complete=False)
    policy._align(SimpleNamespace(time_s=135.,sequence=1350),np.zeros(3),True)
    assert not policy.terminal
    live.update(source_age_s=35.6,identity_source_sequence=1355)
    policy._align(SimpleNamespace(time_s=135.6,sequence=1356),np.zeros(3),True)
    assert policy.terminal and policy.confirmation.sources=={1350,1355}
    assert policy.live_target['source_time_s']==100. and policy.live_target['source_sequence']==1000
