"""Forward-only active observation stays inside the actual fixed certificate."""
from types import SimpleNamespace
import numpy as np
import pytest
from rgbdnav.planning import advance
from rgbd_v2.departure_baseline import DepartureBaseline
from rgbd_v2.policy import DepthV2Policy
from rgbd_v2.body_model import BodyModel
from rgbd_v2.volume_cover import box_polygon
from test_depth_v2_forward_handoff import verified_config


def settings():return dict(distance_m=.05,maximum_center_radius_m=.06,maximum_s=24.,hold_s=.3,view_offsets_rad=[-.7,.7,0.])


@pytest.mark.parametrize('heading',[0.,-1.5])
def test_whole_observation_path_uses_positive_speed_and_fits_fixed_start(heading):
    state=DepartureBaseline(settings());anchor=np.array([.3,-.2,.4]);pose=anchor.copy();pose[2]+=heading+np.pi
    config=verified_config();body=BodyModel.from_config(config);previous=np.zeros(2);radius=0.
    change=np.asarray(config['execution']['max_command_delta_per_control']);previous_pose=pose.copy()
    for i in range(241):
        still=np.max(abs(previous))<.005 and np.linalg.norm(pose[:2]-previous_pose[:2])<.001
        command,status=state.step(pose,anchor,i*.1,i,still,heading)
        assert command[0]>=0 and command[0]<=.05 and abs(command[1])<=.4
        for box in body.boxes:
            corners=box_polygon(box.center,box.size,pose,body.margin)
            assert (np.linalg.norm(corners-anchor[:2],axis=1)<.5).all()
        radius=max(radius,float(np.linalg.norm(pose[:2]-anchor[:2])))
        if state.done:break
        assert state.failure is None
        previous_pose=pose.copy()
        for _ in range(3):
            previous+=np.clip(command-previous,-change,change)
            pose=advance(pose,previous,1./30)
    assert state.done and state.failure is None and .04<radius<.06
    assert i*.1<24. and len(state.views)==3
    assert all(len(v['sources'])>=3 and v['held_s']>=.3-1e-9 for v in state.views)
    direction=np.array([np.cos(anchor[2]+heading),np.sin(anchor[2]+heading)])
    assert .04<-(pose[:2]-anchor[:2])@direction<.06


def test_reexpressing_the_original_anchor_does_not_roll_the_certificate():
    state=DepartureBaseline(settings());pose=np.array([0.,0.,0.]);anchor=pose.copy()
    first,_=state.step(pose,anchor,0.,0,True,0.)
    angle=.3;rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    moved_pose=np.r_[pose[:2]@rotation.T+[.7,-.5],pose[2]+angle]
    moved_anchor=np.r_[anchor[:2]@rotation.T+[.7,-.5],anchor[2]+angle]
    second,_=state.step(moved_pose,moved_anchor,.1,1,True,0.)
    assert np.allclose(first,second)
    command,_=state.step(moved_pose+np.array([.07,0,0]),moved_anchor,.2,2,True,0.)
    assert state.failure=='initial_baseline_center_bound_exceeded' and not command.any()


def test_uncertified_request_never_moves_and_consumes_one_existing_view():
    policy=DepthV2Policy.__new__(DepthV2Policy);policy.departure_baseline=DepartureBaseline(settings())
    policy.departure_baseline_armed=True;policy.view_total_s=0.;policy.view_count=0
    policy.settings=dict(views=dict(total_budget_s=45.,maximum_views=12));policy.bounded_scan=None
    policy.checker=SimpleNamespace(anchor=np.zeros(3));policy._start_motion_view_supported=lambda *args:True
    policy._gate=lambda *args:False;policy.terminal=False
    for seq in range(3):
        command=policy._travel(SimpleNamespace(time_s=seq*.1,sequence=seq),np.zeros(3),True)
        assert not command.any() and policy.status=='initial_baseline_current_motion_not_certified'
    assert policy.view_count==1 and not policy.departure_baseline.done


def test_center_circle_rejection_refines_to_the_entire_fixed_body_geometry():
    cfg=verified_config();body=BodyModel.from_config(cfg);params=settings();params['center_guard_mode']='refine_full_body_certificate'
    state=DepartureBaseline(params);state.started=0.;state.offset=0.;state.mode='turn_view'
    pose=np.array([-.065,.007,-2.1]);anchor=np.zeros(3)
    maximum=max(np.linalg.norm(box_polygon(box.center,box.size,pose,body.margin),axis=1).max() for box in body.boxes)
    assert np.linalg.norm(pose[:2])>.06 and maximum<.5
    command,_=state.step(pose,anchor,1.,1,True,0.,whole_body_in_fixed_certificate=True)
    assert state.failure is None and command[0]==0 and command[1]>0
    assert state.last['center_bound_refined_with_full_body']


def test_an_unproved_body_cannot_override_the_center_guard():
    params=settings();params['center_guard_mode']='refine_full_body_certificate'
    state=DepartureBaseline(params)
    command,_=state.step([-.12,0,0],[0,0,0],0.,0,True,0.,whole_body_in_fixed_certificate=False)
    assert not command.any() and state.failure=='initial_baseline_center_bound_exceeded'


def test_observed_lateral_offset_refines_to_full_geometry_and_turns_before_moving():
    params=settings();params['center_guard_mode']='refine_full_body_certificate'
    state=DepartureBaseline(params);state.started=0.;state.offset=0.;state.mode='advance'
    command,_=state.step([-.027,-.027,-np.pi],[0,0,0],.4,4,True,0.,True)
    assert state.failure is None and command[0]==0 and command[1]<.0
    assert state.last['lateral_guard_refined_with_full_body']


def test_missing_full_geometry_cannot_override_lateral_guard():
    params=settings();params['center_guard_mode']='refine_full_body_certificate'
    state=DepartureBaseline(params);state.started=0.;state.offset=0.;state.mode='advance'
    command,_=state.step([-.027,-.027,-np.pi],[0,0,0],.4,4,True,0.,False)
    assert not command.any() and state.failure=='initial_baseline_lateral_drift'


def test_full_geometry_refinement_still_requires_the_original_motion_gate():
    params=settings();params['center_guard_mode']='refine_full_body_certificate'
    policy=DepthV2Policy.__new__(DepthV2Policy);policy.departure_baseline=DepartureBaseline(params)
    policy.departure_baseline.started=0.;policy.departure_baseline.offset=0.;policy.departure_baseline.mode='advance'
    policy.departure_baseline_armed=True;policy.view_total_s=0.;policy.view_count=1
    policy.settings=dict(views=dict(total_budget_s=45.,maximum_views=12));policy.bounded_scan=None
    config=verified_config();policy.grid=SimpleNamespace(config=config)
    policy.checker=SimpleNamespace(anchor=np.zeros(3),body=BodyModel.from_config(config))
    policy._start_motion_view_supported=lambda *args:True;policy._gate=lambda *args:False;policy.terminal=False
    command=policy._travel(SimpleNamespace(time_s=.4,sequence=4),np.array([-.027,-.027,-np.pi]),True)
    assert not command.any() and policy.status=='initial_baseline_current_motion_not_certified'


@pytest.mark.parametrize('selected_heading',[0.,np.pi/2])
def test_measured_good_heading_can_supply_the_forward_observation_baseline(selected_heading):
    state=DepartureBaseline(settings());anchor=np.zeros(3);pose=np.array([0.,0.,selected_heading])
    command,_=state.step(pose,anchor,0.,0,True,0.,motion_heading_offset=selected_heading)
    command,_=state.step(pose,anchor,.1,1,True,0.,motion_heading_offset=selected_heading)
    assert command[0]>0 and abs(command[1])<1e-8
    pose[:2]=.05*np.array([np.cos(selected_heading),np.sin(selected_heading)])
    command,_=state.step(pose,anchor,1.,2,True,0.,motion_heading_offset=selected_heading)
    assert state.mode=='turn_view' and not command.any()
    assert state.last['measured_translation_progress_m']==pytest.approx(.05)
