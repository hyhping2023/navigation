import numpy as np
import pytest
from femto_dev.navigation import load_development,NativeAdapter,NativeFrame
from femto_dev.three_stage import NativeMotionOdometry
from test_stationary_yaw_recovery import scene


def frontend(enabled=True):
    c=load_development();odo=NativeMotionOdometry(c,NativeAdapter(c));odo.allow_navigation_pivot=enabled
    return odo


def settled(odo):
    for t in np.arange(.0,.7,.1):
        odo.reference=([],None,None,t-.1)
        enabled=odo.navigation_pivot_allowed(t,[0.,.3],[0.,.3])
    return enabled


def test_navigation_pivot_requires_explicit_opt_in():
    assert not settled(frontend(False))


def test_navigation_pivot_requires_continuous_settled_execution_and_reference():
    odo=frontend()
    for t in (0.,.1,.2,.3,.4):
        odo.reference=([],None,None,t-.1)
        assert not odo.navigation_pivot_allowed(t,[0.,.3],[0.,.3])
    odo.reference=([],None,None,.4)
    assert odo.navigation_pivot_allowed(.5,[0.,.3],[0.,.3])
    assert not odo.navigation_pivot_allowed(.6,[0.,.3],[.1,0.])


def test_nonzero_applied_translation_cancels_constraint_even_with_zero_request():
    odo=frontend();assert settled(odo)
    assert not odo.navigation_pivot_allowed(.7,[.01,.3],[0.,.3])


def test_observation_gap_cannot_establish_continuous_zero_translation():
    odo=frontend();assert settled(odo)
    odo.reference=([],None,None,.8)
    assert not odo.navigation_pivot_allowed(.9,[0.,.3],[0.,.3])


def test_reference_before_settling_cannot_be_used_as_a_fixed_pivot():
    odo=frontend();assert settled(odo);odo.reference=([],None,None,.2)
    assert not odo.navigation_pivot_allowed(.7,[0.,.3],[0.,.3])


def test_expired_or_missing_reference_is_not_reset_by_execution_feedback():
    odo=frontend();assert settled(odo);odo.reference=None
    assert not odo.navigation_pivot_allowed(.7,[0.,.3],[0.,.3])
    odo.reference=([],None,None,.2)
    assert not odo.navigation_pivot_allowed(.8,[0.,.3],[0.,.3])


def test_noncausal_feedback_cannot_enable_pivot():
    odo=frontend();assert settled(odo)
    assert not odo.navigation_pivot_allowed(.6,[0.,.3],[0.,.3])


def test_pivot_still_measures_yaw_and_forward_transition_keeps_full_SE2_gate(scene):
    c,_,plane=scene;adapter=NativeAdapter(c);odo=NativeMotionOdometry(c,adapter)
    odo.allow_navigation_pivot=True;odo.allow_stationary_depth_origin=True
    rgb=np.full((c['development']['rgb']['height'],c['development']['rgb']['width'],3),128,np.uint8)
    for i in range(7):
        t=i*.1;native=NativeFrame(rgb,plane(i*.03),t,t,t,i);odo.native_frame=native
        aligned=adapter.aligned_depth_grid(native)
        allowed=odo.navigation_pivot_allowed(t,[0.,.3],[0.,.3])
        odo.stationary_rotation=i<6 or allowed
        result=odo.step(aligned)
        assert result.tracked and result.pose[2]==pytest.approx(i*.03,abs=.001)
    assert allowed and np.allclose(result.pose[:2],0.)
    # Forward execution removes the yaw-only model. A featureless single wall
    # cannot supply full planar translation and must fail its original rank gate.
    assert not odo.navigation_pivot_allowed(.7,[.1,0.],[.1,0.])
    odo.stationary_rotation=False;t=.7
    native=NativeFrame(rgb,plane(.18,position=1.79),t,t,t,7);odo.native_frame=native
    assert not odo.step(adapter.aligned_depth_grid(native)).tracked
