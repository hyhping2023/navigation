"""Finite transit endpoint and stopped follower recovery, from native V3-v2."""
from types import SimpleNamespace
import numpy as np
from test_v3_bearing_and_pivot import policy
from rgbd_v3.trajectory import transit_command


def test_small_lateral_arrival_completes_observation_waypoint():
    command,done=transit_command([.6,.03,0],[[0,0],[.6,0]])
    assert done and not command.any()


def test_overshot_endpoint_is_never_chased_with_virtual_forward_goal():
    command,done=transit_command([.65,.01,0],[[0,0],[.6,0]])
    assert not done and not command.any()


def test_stopped_off_route_follower_returns_to_planning(policy):
    policy.transit_path=np.array([[0,0],[1,0]]);policy.transit_role='exploration'
    command=policy._travel(SimpleNamespace(time_s=2.),np.array([.5,.08,0]),True)
    assert not command.any() and policy.transit_path is None
    assert policy.status=='v3_transit_tracking_stop_replan'
    command=policy._travel(SimpleNamespace(time_s=2.1),np.array([.5,.08,0]),True)
    assert policy.transit_path is not None


def test_original_native_near_endpoint_does_not_accelerate_past_goal():
    path=[[0.,0.],[.41148117692639197,.4366729222602098]]
    pose=[.394352835834953,.4603379621632713,.7279874612683191]
    command,done=transit_command(pose,path)
    assert done and not command.any()


def test_observation_handover_waits_for_stop_then_clears_route(policy):
    policy.transit_role='exploration';route=np.array([[0,0],[.6,0]]);policy.transit_path=route
    pose=np.array([.6,.03,0])
    command=policy._travel(SimpleNamespace(time_s=2.),pose,False)
    assert not command.any() and policy.transit_path is route
    command=policy._travel(SimpleNamespace(time_s=2.1),pose,True)
    assert not command.any() and policy.transit_path is None and len(policy.atlas.visits)==1
