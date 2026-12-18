import dataclasses
import socket
import threading
import numpy as np
import pytest

from kitchen_adapter.contracts import Action, Observation, Geometry, Plan, load_config
from kitchen_adapter.actions import ExclusiveExecutor, TokenController, command
from kitchen_adapter.geometry import base_from_camera, camera_intrinsics, masked_points, RGBMetricPnP
from kitchen_adapter.protocol import send_packet, receive_packet
from kitchen_adapter.server import serve_connection


def geometry(x=0., y=0., yaw=0., tracked=True):
    pose=np.eye(4); pose[:2,3]=[x,y]
    pose[:2,:2]=[[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]
    return Geometry(np.ones((480,640),np.float32),pose,pose,tracked,100)


def test_no_privileged_observation_fields():
    assert {f.name for f in dataclasses.fields(Observation)}=={"rgb","time_s","previous_action"}
    with pytest.raises(TypeError):
        Observation(np.zeros((480,640,3),np.uint8),0,Action.PAUSE,depth=np.ones((480,640)))
    with pytest.raises(ValueError):
        geometry().source == Geometry(np.ones((480,640)),np.eye(4),np.eye(4),True,1,"simulator")


def test_source_vocabulary_and_exclusive_commands():
    config=load_config(); e=config["execution"]
    assert config["action_names"]==[a.name for a in Action]
    for action in Action:
        v,w=command(action,e)
        assert v*w==0
    assert command(Action.BACKWARD,e)[0]<0


def test_turn_translation_and_reversal_brake_before_switch():
    e=load_config()["execution"]; executor=ExclusiveExecutor(e)
    action,desired=executor.step(Action.TURN_LEFT,0,np.array([.18,0]),.18,0)
    assert action==Action.PAUSE and np.all(desired==0)
    action,_=executor.step(Action.TURN_LEFT,.2,np.zeros(2),.01,0)
    assert action==Action.PAUSE
    action,desired=executor.step(Action.TURN_LEFT,.4,np.zeros(2),0,0)
    assert action==Action.TURN_LEFT and desired[0]==0
    action,_=executor.step(Action.TURN_RIGHT,.6,np.array([0,.4]),0,.4)
    assert action==Action.PAUSE


def test_minimum_hold_does_not_block_emergency_pause():
    e=load_config()["execution"]; executor=ExclusiveExecutor(e)
    executor.step(Action.FORWARD,0,np.zeros(2),0,0)
    action,_=executor.step(Action.PAUSE,.1,np.array([.06,0]),.06,0)
    assert action==Action.PAUSE


def test_no_frontier_cannot_be_arrival():
    controller=TokenController(load_config()["execution"])
    plan=Plan(np.empty((0,2)),"no_frontier",rotation_safe=False)
    for t in [0.,1.,3.]:
        action,reason=controller.decide(plan,geometry(),t,True)
        assert action==Action.PAUSE and reason in ("no_frontier","recovery_replan")


def test_arrival_requires_reliable_target_heading_and_two_fresh_detections():
    controller=TokenController(load_config()["execution"])
    plan=Plan(np.array([[0.,0.]]),"target",np.array([1.,0.]),0.,True,.5,0.,True)
    assert controller.decide(plan,geometry(),0,True,1)[0]==Action.PAUSE
    assert controller.decide(plan,geometry(),.1,True,1)[0]==Action.PAUSE
    assert controller.decide(plan,geometry(),.5,True,2)[0]==Action.ARRIVE
    controller.reset()
    assert controller.decide(plan,geometry(yaw=.3),0,True,1)[0]==Action.TURN_RIGHT


def test_tracking_loss_pauses_without_updating_arrival():
    controller=TokenController(load_config()["execution"])
    plan=Plan(np.array([[0.,0.]]),"target",np.array([1.,0.]),0.,True,.5,0.,True)
    assert controller.decide(plan,geometry(tracked=False),0,True)[0]==Action.PAUSE
    assert controller.arrival_count==0


def test_truncated_path_cannot_signal_arrival():
    controller=TokenController(load_config()["execution"])
    plan=Plan(np.array([[0.,0.]]),"target",np.array([1.,0.]),0.,True,.5,0.,True,path_complete=False)
    assert all(controller.decide(plan,geometry(),t,True)[0]!=Action.ARRIVE for t in [0.,.5,1.])


def test_stale_path_start_does_not_trigger_reverse():
    controller=TokenController(load_config()["execution"])
    plan=Plan(np.array([[0.,0.],[1.,0.]]),"explore",clearance_forward_m=.5,
        clearance_backward_m=.5,rotation_safe=True)
    assert controller.decide(plan,geometry(x=.1),.5,False)[0]==Action.FORWARD


def test_blind_reverse_and_blocked_rotation_rejected():
    controller=TokenController(load_config()["execution"])
    path=np.array([[0.,0.],[-1.,0.]])
    plan=Plan(path,"explore",clearance_forward_m=.5,clearance_backward_m=0.,rotation_safe=False)
    action,reason=controller.decide(plan,geometry(),0,False)
    assert action==Action.PAUSE and reason=="rotation_blocked"
    plan=dataclasses.replace(plan,clearance_backward_m=.5,rotation_safe=True,path_version=1)
    assert controller.decide(plan,geometry(),.5,False)[0]==Action.BACKWARD


def test_camera_extrinsics_include_forward_offset_and_optical_axis():
    cfg=load_config()["camera"]; transform=base_from_camera(cfg)
    assert transform[0,3]==pytest.approx(.13,abs=1e-6)
    assert transform[2,3]==pytest.approx(.98,abs=1e-6)
    assert transform[0,2]>.9 and transform[2,2]<0
    assert np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-6)


def test_point_projection_uses_meters_and_pixel_mask():
    cfg=load_config()["camera"]; k=camera_intrinsics(cfg)
    depth=np.full((480,640),2.,np.float32)
    mask=np.zeros_like(depth,dtype=bool); mask[240,320]=True
    points=masked_points(depth,mask,k,np.eye(4),.15,5,stride=1)
    assert np.allclose(points,[[0,0,2]])
    depth[240,320]=np.nan
    assert len(masked_points(depth,mask,k,np.eye(4),.15,5))==0


def test_visual_odometry_recovers_small_image_translation_without_pose_input():
    class ConstantDepth:
        def predict(self,rgb): return np.full((480,640),2.,np.float32)
    rng=np.random.default_rng(0)
    rgb=rng.integers(0,256,(480,640,3),dtype=np.uint8)
    cfg=load_config(); odometry=RGBMetricPnP(cfg,ConstantDepth())
    first=odometry.step(Observation(rgb,0.,Action.PAUSE))
    shifted=np.roll(rgb,-3,axis=1)
    second=odometry.step(Observation(shifted,.1,Action.FORWARD))
    assert first.tracked and second.tracked and second.inliers>=cfg["geometry"]["min_tracking_inliers"]
    assert np.linalg.norm(second.map_from_base[:2,3])==pytest.approx(6/camera_intrinsics(cfg["camera"])[0,0],abs=.005)
    with pytest.raises(ValueError): odometry.step(Observation(shifted,.1,Action.PAUSE))


def test_wire_boundary_rejects_depth_and_target_coordinates():
    class Policy:
        def reset(self,category): return {"ok":True}
        def step(self,obs): raise AssertionError("Privileged request reached policy")
    a,b=socket.socketpair()
    thread=threading.Thread(target=serve_connection,args=(b,Policy()))
    thread.start()
    try:
        send_packet(a,{"op":"health"})
        health,_=receive_packet(a)
        assert health["ready"] and health["pid"]>0
        send_packet(a,{"op":"health","goal_xy":[0,0]})
        invalid,_=receive_packet(a)
        assert "Health accepts no observations" in invalid["error"]
        send_packet(a,{"op":"step","time_s":0.,"previous_action":4,"goal_xy":[0,0]},
            {"rgb":np.zeros((480,640,3),np.uint8),"depth":np.ones((480,640))})
        result,_=receive_packet(a)
        assert "accepts only RGB" in result["error"]
    finally:
        a.close(); thread.join(timeout=3); b.close()
    assert not thread.is_alive()


def test_same_layout_split_names_preserved():
    from kitchen_adapter.dataset import canonical_split
    assert canonical_split("val")=="validation_same_layout"
    assert canonical_split("test")=="test_same_layout"
    with pytest.raises(ValueError): canonical_split("random_resplit")


def test_spinning_statistics_use_real_time_intervals():
    from kitchen_adapter.evaluation import motion_statistics
    states=np.zeros((4,21));states[:,1]=[0.,.1,.2,.3];states[:,5]=1.
    states[:2,14]=.4
    result=motion_statistics(states)
    assert result["stationary_rotation_s"]==pytest.approx(.2)
    assert result["longest_stationary_rotation_s"]==pytest.approx(.2)


def test_policy_failure_remains_in_full_evaluation_denominator(tmp_path):
    from kitchen_adapter.evaluation import write_json,sha256,summarize
    cases=[{"id":"success_case"},{"id":"failed_policy_case"}]
    write_json(tmp_path/"manifest.json",{"cases":cases,"split":"test_same_layout","subset":False,"scope":"test fixture"})
    for case,outcome in zip(cases,["success","policy_error"]):
        folder=tmp_path/"episodes"/case["id"]
        write_json(folder/"result.json",{"outcome":outcome,"initial_state_agreement":{"passed":True},
            "robot_pose_written_during_execution":False,"spl":float(outcome=="success")})
        write_json(folder/"complete.json",{"sha256":{"result.json":sha256(folder/"result.json")}})
    result=summarize(tmp_path)
    assert result["completed_episodes"]==2 and result["success_rate"]==.5
    assert result["outcomes"]=={"success":1,"policy_error":1}
