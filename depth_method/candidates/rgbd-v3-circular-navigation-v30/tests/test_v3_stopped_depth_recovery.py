"""Stopped relocalization needs measured, bounded, repeated depth consensus."""
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_circular_navigation import config, policy
from test_v3_depth_consensus import run
import rgbd_v3.localization as module
from rgbdnav.odometry import Tracking


def test_only_one_fine_scale_is_insufficient_but_full_density_can_confirm(policy,monkeypatch):
    fit,detail,calls=run(policy,monkeypatch,{2:dict(translation=.012),1:dict(translation=.0115)})
    assert fit is not None and detail['consensus_strides']==[2,1]
    assert fit[1][0]==.0115


def test_full_density_remains_lazy_when_original_pair_agrees(policy,monkeypatch):
    fit,detail,calls=run(policy,monkeypatch,{6:dict(translation=.001),4:dict(translation=.001)})
    assert {s for s,_ in calls}=={6,4}


@pytest.fixture
def recovery(policy,monkeypatch):
    slam=policy.odometry
    slam.native_reference=(np.empty((0,3)),None,0.,np.zeros(3))
    slam.loss_since=.1
    monkeypatch.setattr(module.KeyframeSLAM,'step',lambda self,f:Tracking(self.pose.copy(),False,0,'rgbd_reference_lost_requires_reset'))
    monkeypatch.setattr(slam,'depth_motion_fit',lambda d:(np.eye(2),np.array([-.02,0.]),120,.001))
    slam.feature_pixels=np.empty((0,2))
    monkeypatch.setattr(slam,'native_features',lambda:(np.empty((0,3)),None))
    stored=[]
    monkeypatch.setattr(slam,'store_reference',lambda *args:stored.append(args[2]))
    for t in (.4,.5,.6,.7,.8):slam.navigation_pivot_allowed(t,[0,0],[0,0])
    return slam,stored


def step(slam,stamp,applied=(0,0),requested=(0,0)):
    slam.navigation_pivot_allowed(stamp,applied,requested)
    return slam.step(SimpleNamespace(time_s=stamp,sequence=int(stamp*10),depth_m=object()))


def test_two_stopped_measurements_recover_without_retiming_old_source(recovery):
    slam,stored=recovery
    assert not step(slam,.9).tracked and not stored
    assert slam.native_reference[2]==0.
    result=step(slam,1.)
    assert result.tracked and result.reason=='v3_stopped_depth_reference_recovered'
    assert np.allclose(result.pose,[.02,0,0]) and stored==[1.]
    assert slam.relocalized and slam.loss_since is None
    assert not slam.stopped_recovery_diagnostic['pose_from_commands']


@pytest.mark.parametrize('feedback,previous_command', [((.01,0),(0,0)),((0,.01),(0,0)),((0,0),(.01,0)),((0,0),(0,.01))])
def test_any_translation_or_rotation_prevents_stopped_recovery(recovery,feedback,previous_command):
    slam,stored=recovery
    assert not step(slam,.9,feedback,previous_command).tracked
    assert not stored and slam._recovery_zero_since is None


def test_expired_reference_cannot_be_revived(recovery):
    slam,stored=recovery
    for t in np.arange(.9,2.2,.1):slam.navigation_pivot_allowed(float(t),[0,0],[0,0])
    assert not slam.step(SimpleNamespace(time_s=2.1,sequence=21,depth_m=object())).tracked
    assert not stored and slam.native_reference[2]==0.


def test_different_stopped_measurements_are_not_averaged(recovery,monkeypatch):
    slam,stored=recovery
    step(slam,.9)
    monkeypatch.setattr(slam,'depth_motion_fit',lambda d:(np.eye(2),np.array([-.04,0]),120,.001))
    assert not step(slam,1.).tracked and not stored
    assert slam.stopped_recovery_diagnostic['confirmations']==1


def test_motion_outside_local_recovery_bound_remains_lost(recovery,monkeypatch):
    slam,stored=recovery
    monkeypatch.setattr(slam,'depth_motion_fit',lambda d:(np.eye(2),np.array([-.1,0]),120,.001))
    assert not step(slam,.9).tracked and not stored
    assert slam.stopped_recovery_diagnostic['status']=='bounded_recovery_motion_rejected'


def test_recovery_attempts_are_bounded(recovery,monkeypatch):
    slam,stored=recovery;calls=[]
    monkeypatch.setattr(slam,'depth_motion_fit',lambda d:calls.append(d))
    for t in (.9,1.,1.1,1.2,1.3):assert not step(slam,t).tracked
    assert len(calls)==3 and not stored


def test_missing_or_discontinuous_feedback_cannot_certify_stopping(recovery):
    slam,stored=recovery
    # No feedback for this input frame, then a time gap: both reject recovery.
    assert not slam.step(SimpleNamespace(time_s=.9,sequence=9,depth_m=object())).tracked
    assert not step(slam,1.5).tracked and not stored


def test_saved_graph_relocalization_does_not_use_same_run_local_reference(recovery):
    slam,stored=recovery;slam.localization_required=True
    assert not step(slam,.9).tracked and not stored
