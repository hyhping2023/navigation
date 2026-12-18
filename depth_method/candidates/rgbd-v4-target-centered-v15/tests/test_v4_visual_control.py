"""Local steering follows the observed image and exit follows observed poses."""
from types import SimpleNamespace
import numpy as np
import pytest
from test_v4_target_centered import config,policy
from rgbd_v4.visual_control import command,ObservedTracePlan


def live(error,yaw):return dict(valid=True,horizontal_complete=True,source_age_s=.1,
    center_error=error,centering_yaw_error_rad=yaw)
def gap(distance=.4):return dict(valid=True,associated_with_target=True,front_gap_m=distance)


@pytest.mark.parametrize('pixel_error,yaw,sign',[(-.04,.07,1),(.04,-.07,-1)])
def test_local_steering_turns_toward_image_target(config,pixel_error,yaw,sign):
    p=config['development']['stage2_navigation']['v4']
    v=command(live(pixel_error,yaw),gap(),p)
    assert v[0]>.0 and v[1]*sign>0 and abs(v[1])<=.08


def test_large_image_offset_stops_translation_and_centers_without_retrace(config):
    p=config['development']['stage2_navigation']['v4']
    v=command(live(-.093,.16),gap(),p)
    assert v[0]==0 and v[1]==pytest.approx(.08)


def test_center_deadband_avoids_unnecessary_rotation(config):
    p=config['development']['stage2_navigation']['v4']
    v=command(live(.01,-.02),gap(),p)
    assert v[0]==.03 and v[1]==0


@pytest.mark.parametrize('kind',['stale','cropped','missing_range','wrong_workarea','too_close'])
def test_visual_controller_does_not_advance_without_current_usable_evidence(config,kind):
    p=config['development']['stage2_navigation']['v4'];a=live(-.03,.05);b=gap()
    if kind=='stale':a['source_age_s']=1.1
    elif kind=='cropped':a['horizontal_complete']=False
    elif kind=='missing_range':b['valid']=False
    elif kind=='wrong_workarea':b['associated_with_target']=False
    else:b['front_gap_m']=.14
    assert not command(a,b,p).any()


def test_observed_return_trace_keeps_each_keyframe_binding():
    records=[dict(anchor=1,pose=[0.,0.,0.],time_s=1.,sequence=10),
             dict(anchor=2,pose=[.2,.01,.05],time_s=2.,sequence=20)]
    trace=ObservedTracePlan.make(records,20,2.)
    slam=SimpleNamespace(source_pose=lambda a,p:np.asarray(p)+np.array([a*.01,0,0]))
    poses,start=trace.current(slam)
    assert np.allclose(poses[:,0],[.01,.22]) and start[0]==.01
    records[-1]['pose'][0]=9.
    assert trace.current(slam)[0][-1,0]==pytest.approx(.22)


def test_recovery_exit_never_contains_the_unexecuted_future_endpoint(policy):
    from rgbd_v3.trajectory import DockPlan
    policy.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:np.asarray(p))
    policy.stage=3;policy.phase='entry';policy.grid.current_pose=np.array([.1,0,0]);policy.grid.time=1.
    policy.native_frame=SimpleNamespace(sequence=10)
    path=np.array([[0.,0,0],[.35,0,0]])
    policy.dock_plan=DockPlan.make(0,[0,0,0],[0,0,0],path,1,0.)
    for index,x in enumerate([0.,.05,.1]):policy.entry_history.record(policy.odometry,np.array([x,0,0]),index*.5,index,True)
    policy._request_entry_recovery('current_image_unavailable')
    poses,staging=policy.dock_plan.current(policy.odometry)
    policy._start_recovery_exit(np.array([.1,0,0]),poses,staging)
    reverse,_=policy.dock_plan.current(policy.odometry)
    assert reverse[:,0].max()==pytest.approx(.1) and policy.phase=='exit'


def test_visible_region_center_is_independent_of_asset_handle_bounds():
    from evaluation.visible_target import assess
    review=dict(left_edge_interval_px=[435,445],right_edge_interval_px=[845,855],target_identity_confirmed=True,horizontal_extent_complete=True)
    v=assess(review,.217,True)
    assert v['success'] and v['centered']


def test_visible_center_review_rejects_uncertain_or_cropped_target():
    from evaluation.visible_target import assess
    review=dict(left_edge_interval_px=[200,250],right_edge_interval_px=[790,850],target_identity_confirmed=True,horizontal_extent_complete=True)
    assert not assess(review,.2,True)['success']
    review.update(left_edge_interval_px=[435,445],right_edge_interval_px=[845,855],horizontal_extent_complete=False)
    assert not assess(review,.2,True)['success']
