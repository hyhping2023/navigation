"""A transient bearing boundary cannot erase a completed entry heading."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.policy import DepthV2Policy


def policy(history=False):
    p=DepthV2Policy.__new__(DepthV2Policy)
    p.settings={'target_approach_corridor':deepcopy(load_nav3d()['development']['stage2_navigation']['target_approach_corridor'])}
    p.recover_forward_capture=True;p.approach_corridor_prepared=False;p.approach_corridor_phase='position'
    p.approach_corridor_diagnostics=None;p.grid=SimpleNamespace(revision=1)
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,pose:pose.copy())
    p.forward_capture_reference=(0,np.zeros(3)) if history else None
    return p


def test_current_heading_can_recover_a_previously_completed_entry():
    p=policy(True);goal=np.zeros(3)
    # First exceed the original 0.65 rad bearing gate, then return inside it.
    selected,prepared=p._target_approach_goal(np.array([-.2,.153,0.]),goal)
    assert not prepared and not np.allclose(selected,goal)
    selected,prepared=p._target_approach_goal(np.array([-.2,.148,0.]),goal)
    assert prepared and np.array_equal(selected,goal)
    assert p.approach_corridor_diagnostics['recaptured_after_completed_entry']
    assert not p.approach_corridor_diagnostics['motion_authority']


def test_recorded_79p8_to_80p0_transition_recovers_without_returning_to_the_old_entry():
    p=policy();p.approach_corridor_prepared=True
    old_goal=np.array([.10827038901497693,-1.4416557384521558,-2.827132489196139])
    assert p._target_approach_goal(np.array([.2583082646496669,-1.2362005093777937,-2.8352628184567963]),old_goal)[1]
    assert not p._target_approach_goal(np.array([.25279321570747804,-1.2377952273444786,-2.8400454582505894]),old_goal)[1]
    new_goal=np.array([.1075871804285019,-1.4366557216813396,-2.8274294041519874])
    selected,prepared=p._target_approach_goal(np.array([.2510133257488167,-1.2392409454406266,-2.8385238760050338]),new_goal)
    assert prepared and np.array_equal(selected,new_goal)


def test_initial_entry_preparation_is_not_skipped():
    p=policy(False)
    _,prepared=p._target_approach_goal(np.array([-.3,.15,0.]),np.zeros(3))
    assert not prepared and p.forward_capture_reference is None


@pytest.mark.parametrize('pose',[[.1,0.,0.],[-.4,.21,0.],[-.3,.15,-.15],[-.2,.153,0.]])
def test_original_forward_lateral_heading_and_bearing_limits_remain(pose):
    p=policy(True);_,prepared=p._target_approach_goal(np.asarray(pose),np.zeros(3))
    assert not prepared


def test_a_changed_surface_axis_discards_the_old_entry_reference():
    p=policy(True)
    _,prepared=p._target_approach_goal(np.array([-.3,.15,.09]),np.array([0.,0.,.09]))
    assert not prepared and p.forward_capture_reference is None


def test_map_reexpression_uses_the_corrected_entry_reference():
    p=policy(True);angle=.1;c,s=np.cos(angle),np.sin(angle)
    p.odometry.source_pose=lambda anchor,pose:pose+np.array([0.,0.,angle])
    xy=np.array([[c,-s],[s,c]])@np.array([-.3,.15])
    _,prepared=p._target_approach_goal(np.r_[xy,angle],np.array([0.,0.,angle]))
    assert prepared


def test_an_implicit_profile_keeps_its_original_entry_behavior():
    p=policy(True);p.recover_forward_capture=False
    _,prepared=p._target_approach_goal(np.array([-.3,.15,0.]),np.zeros(3))
    assert not prepared
