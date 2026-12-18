"""Observe the departure boundary from farther away using forward body motion."""
from types import SimpleNamespace
import numpy as np
import pytest
from rgbdnav.planning import advance
from rgbd_v2.departure_baseline import DepartureBaseline
from rgbd_v2.policy import DepthV2Policy
from rgbd_v2.body_model import BodyModel
from rgbd_v2.volume_cover import box_polygon
from test_depth_v2_forward_handoff import verified_config


def parameters():
    return dict(distance_m=.05,maximum_center_radius_m=.06,maximum_s=24.,hold_s=.3,
                view_offsets_rad=[.7,0.,-.7],motion_heading_offset_rad=np.pi)


@pytest.mark.parametrize('heading',[0.,1.5])
def test_turn_translation_and_three_observations_fit_the_existing_bounds(heading):
    state=DepartureBaseline(parameters());anchor=np.array([.3,-.2,.4]);pose=anchor.copy();pose[2]+=heading
    config=verified_config();body=BodyModel.from_config(config);previous=np.zeros(2);previous_pose=pose.copy()
    change=np.asarray(config['execution']['max_command_delta_per_control'])
    for i in range(241):
        stopped=np.max(abs(previous))<.005 and np.linalg.norm(pose[:2]-previous_pose[:2])<.001
        command,status=state.step(pose,anchor,i*.1,i,stopped,heading,motion_heading_offset=np.pi)
        assert 0<=command[0]<=.05 and abs(command[1])<=.4
        for box in body.boxes:
            assert (np.linalg.norm(box_polygon(box.center,box.size,pose,body.margin)-anchor[:2],axis=1)<.5).all()
        if state.done:break
        assert state.failure is None
        previous_pose=pose.copy()
        for _ in range(3):
            previous+=np.clip(command-previous,-change,change)
            pose=advance(pose,previous,1./30)
    assert state.done and i*.1<24. and len(state.views)==3
    assert all(len(v['sources'])>=3 and v['held_s']>=.3-1e-9 for v in state.views)
    direction=np.array([np.cos(anchor[2]+heading),np.sin(anchor[2]+heading)])
    assert .04<-(pose[:2]-anchor[:2])@direction<.06


@pytest.mark.parametrize('view_ok,gate_ok',[(True,False),(False,True)])
def test_an_away_observation_still_requires_current_view_and_full_motion_proof(view_ok,gate_ok):
    p=DepthV2Policy.__new__(DepthV2Policy);p.departure_baseline=DepartureBaseline(parameters())
    p.departure_baseline_armed=True;p.view_total_s=0.;p.view_count=0;p.terminal=False
    p.settings=dict(views=dict(total_budget_s=45.,maximum_views=12))
    p.bounded_scan=SimpleNamespace(departure_offset=0.,baseline_motion_offset=0.)
    p.checker=SimpleNamespace(anchor=np.zeros(3));p._start_motion_view_supported=lambda *args:view_ok
    p._gate=lambda *args:gate_ok;pose=np.array([0.,0.,np.pi])
    for seq in range(3):assert not p._travel(SimpleNamespace(time_s=seq*.1,sequence=seq),pose,True).any()
    assert p.departure_baseline.motion_offset==np.pi
    assert p.view_count==1 and p.status=='initial_baseline_current_motion_not_certified'
