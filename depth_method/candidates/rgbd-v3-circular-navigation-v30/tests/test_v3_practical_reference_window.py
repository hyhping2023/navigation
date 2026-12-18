"""A strict endpoint reserve must not mislabel small measurement noise as motion."""
import math
import numpy as np
from test_v3_bearing_and_pivot import policy
from test_v3_approach_reference import locked, fresh
from test_v3_frontal_handover import frame


def test_small_plane_yaw_change_uses_practical_endpoint_window(policy):
    locked(policy);original=policy.approach_reference.plan
    for stamp in (2.,2.5,3.):
        fresh(policy,stamp,[.45,.06,-.009])
        allowed,conflict=policy.approach_reference.check(policy,frame(stamp),np.array([.45,.019,.019]))
        assert allowed and not conflict
    d=policy.approach_reference.last
    assert d['live_plane_assessment']['original_strict_window_valid'] is False
    assert d['live_plane_assessment']['valid'] is True
    assert policy.approach_reference.plan is original and not policy.approach_reference.pending


def test_small_yaw_change_does_not_interrupt_entry_or_replace_reference(policy):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    original=policy.approach_reference.plan;trajectory=policy.dock_plan.identifier
    for stamp in (2.1,2.6,3.1):
        fresh(policy,stamp,[.45,.06,-.03])
        policy.grid.time=stamp;policy.grid.free_at.fill(stamp)
        command=policy._align(frame(stamp),np.array([.10,0.,0.]),True)
        assert command[0]>0 and policy.phase=='entry'
    assert policy.approach_reference.plan is original and policy.dock_plan.identifier==trajectory
    assert policy.entry_replans==0


def test_plane_translation_disagreement_still_requires_three_sources(policy):
    locked(policy)
    for i,stamp in enumerate((2.,2.5,3.)):
        fresh(policy,stamp,[.48,0.,0.])
        allowed,conflict=policy.approach_reference.check(policy,frame(stamp),np.array([.45,0.,0.]))
        assert not allowed and conflict==(i==2)


def test_plane_yaw_disagreement_still_requests_recovery(policy):
    locked(policy)
    for i,stamp in enumerate((2.,2.5,3.)):
        fresh(policy,stamp,[.45,0.,.12])
        allowed,conflict=policy.approach_reference.check(policy,frame(stamp),np.array([.45,0.,0.]))
        assert not allowed and conflict==(i==2)


def test_stable_plane_with_unusable_endpoint_holds_without_claiming_target_moved(policy):
    locked(policy);original=policy.approach_reference.plan
    for stamp in (2.,2.5,3.):
        fresh(policy,stamp,[.45,0.,-.07])
        allowed,conflict=policy.approach_reference.check(policy,frame(stamp),np.array([.45,0.,.02]))
        assert not allowed and not conflict
    assert policy.approach_reference.plan is original and not policy.approach_reference.pending
    assert policy.approach_reference.last['reason']=='stable_reference_endpoint_outside_practical_window'


def test_practical_reference_never_refreshes_original_geometry_time(policy):
    locked(policy)
    fresh(policy,3.,[.45,0.,-.03])
    assert policy.approach_reference.check(policy,frame(3.),np.array([.45,0.,0.]))==(True,False)
    assert policy.approach_reference.plan.target_time_s==1.9


def test_recorded_v28_failure_is_inside_practical_window_with_bounded_plane_change(policy):
    # Original 80.6 s diagnostic. Triangle inequality bounds the unknown signed
    # plane-yaw change without inventing a raw measurement or future movement.
    p=policy.v3['practical_docking'];r=policy.v3['approach_reference']
    frozen_yaw=.018443378930626086;live_yaw=.0276091454650027
    assert live_yaw>math.radians(3)-.025
    assert live_yaw<=p['yaw_max_rad']-p['yaw_buffer_rad']
    assert frozen_yaw+live_yaw<r['yaw_consistency_rad']
    assert abs(-.00820312634687538)<r['plane_consistency_m']
    assert p['front_gap_min_m']+p['position_buffer_m']<.15127118669918066<p['front_gap_max_m']-p['position_buffer_m']
    assert .018972771858046335<p['lateral_max_m']-p['position_buffer_m']
