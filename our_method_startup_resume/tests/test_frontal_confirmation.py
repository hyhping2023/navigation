import numpy as np
import pytest
from rgbnav.frontal_confirmation import FrontalConfirmation


def front():
    return dict(center_xy=np.array([1.,0.]),normal_xy=np.array([-1.,0.]),
        plane_ready=True,geometry_ready=False,metric_geometry_sources=3,
        metric_center_source_times_s=[1.])


def start():
    state=FrontalConfirmation();pose=np.zeros(3);camera=np.eye(4)
    assert state.start(1.,pose,camera,front(),confirmed=True,pose_good=True)
    return state,pose,camera


def test_brake_then_bounded_forward_camera_peek_preserves_stereo_source_requirement():
    state,pose,camera=start()
    command,reason=state.command(1.,pose,[.15,0.],front(),confirmed=True,pose_good=True)
    assert np.array_equal(command,[0.,0.]) and 'brake' in reason
    command,reason=state.command(1.5,pose,[0.,0.],front(),confirmed=True,pose_good=True)
    assert command[0]==0. and command[1]>0.
    assert front()['metric_geometry_sources']==3
    pose[2]=.08
    command,reason=state.command(1.9,pose,[0.,.02],front(),confirmed=True,pose_good=True)
    assert np.array_equal(command,[0.,0.]) and state.phase=='hold'
    assert state.command(3.5,pose,[0.,0.],front(),confirmed=True,pose_good=True) is None
    assert not state.active and not state.start(3.5,pose,camera,front(),confirmed=True,pose_good=True)


@pytest.mark.parametrize('invalid',['oblique','stale','no_center','unconfirmed','bad_pose','two_stereo_sources'])
def test_peek_never_turns_unverified_metric_or_oblique_views_into_docking_evidence(invalid):
    state=FrontalConfirmation();pose=np.zeros(3);camera=np.eye(4);f=front()
    if invalid=='oblique':camera[1,3]=.6
    if invalid=='stale':f['metric_center_source_times_s']=[0.]
    if invalid=='no_center':f['metric_center_source_times_s']=[]
    if invalid=='two_stereo_sources':f['metric_geometry_sources']=2
    assert not state.start(1.,pose,camera,f,confirmed=invalid!='unconfirmed',pose_good=invalid!='bad_pose')


def test_new_center_evidence_releases_observation_immediately():
    state,pose,camera=start();f=front();f['geometry_ready']=True
    assert state.command(1.1,pose,[0.,0.],f,confirmed=True,pose_good=True) is None
    assert not state.active and state.result=='center_confirmed'


def test_peek_changes_direction_to_keep_a_large_full_object_in_view():
    state=FrontalConfirmation();pose=np.zeros(3);camera=np.eye(4)
    assert state.start(1.,pose,camera,front(),confirmed=True,pose_good=True,
        horizontal_support=(55.,616.,337.,320.,640.))
    assert state.heading<-.06 # Positive yaw would clip the right extent.


def test_clipped_or_too_wide_object_requires_a_new_staging_pose_instead_of_peek():
    state=FrontalConfirmation()
    assert not state.start(1.,np.zeros(3),np.eye(4),front(),confirmed=True,pose_good=True,
        horizontal_support=(5.,634.,337.,320.,640.))
