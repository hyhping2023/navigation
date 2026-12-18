"""Practical completion must stop safely, preserve identity and retrace only seen poses."""
import math
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy
from test_v3_approach_reference import locked, fresh
from test_v3_frontal_handover import frame
from rgbd_v3.practical_dock import geometry, CompletedEntryTrace


def entry(policy):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    assert policy.phase=='entry'
    return policy.dock_plan.identifier


def step(policy,stamp,pose,stopped=True):
    fresh(policy,stamp,[.45,0.,0.])
    policy.grid.time=stamp;policy.grid.free_at.fill(stamp)
    policy.grid.current_pose=np.asarray(pose)
    return policy._align(frame(stamp),np.asarray(pose),stopped)


def test_practical_region_precedes_heading_rejection_and_precise_endpoint(policy):
    identity=entry(policy);pose=np.array([.38,0.,.06])
    command=step(policy,2.1,pose)
    assert not command.any() and policy.phase=='entry'
    assert policy.status=='v3_practical_arrival_confirming' and not policy.terminal
    assert policy.dock_plan.identifier==identity and policy.entry_replans==0
    assert np.linalg.norm(policy.dock_plan.current(policy.odometry)[0][-1,:2]-pose[:2])>.012


def test_current_applied_motion_brakes_before_confirming(policy):
    entry(policy);policy.current_applied=np.array([.03,0.])
    command=step(policy,2.1,[.38,0.,.03],False)
    assert not command.any() and not policy.terminal
    assert policy.status=='v3_practical_arrival_braking'
    assert policy.practical_dock.since is None


def test_three_fresh_stopped_measurements_finish_without_reentry(policy):
    entry(policy);reference=policy.approach_reference.plan
    for stamp in (2.1,2.6,3.1):
        assert not step(policy,stamp,[.38,0.,.06]).any()
    assert policy.terminal and policy.status=='arrived_rgbd_confirmed'
    assert policy.approach_reference.plan is reference and policy.entry_replans==0
    assert policy.practical_dock.last['native_brake_certified']


def test_repeated_depth_source_cannot_confirm_practical_arrival(policy):
    entry(policy);fresh(policy,2.1,[.45,0.,0.])
    for stamp in (2.1,2.6,3.1):
        policy._align(frame(stamp),np.array([.38,0.,.06]),True)
    assert not policy.terminal and len(policy.practical_dock.samples)==1


def test_losing_region_resets_stopped_confirmation(policy):
    entry(policy);step(policy,2.1,[.38,0.,.03])
    step(policy,2.6,[.25,0.,.0])
    assert policy.practical_dock.since is None and not policy.practical_dock.samples


def test_missing_range_does_not_complete_even_inside_region(policy):
    entry(policy);policy.target.fix.update(geometry_reused=True,time_s=2.1)
    command=policy._align(frame(2.1),np.array([.38,0.,.03]),True)
    assert not command.any() and not policy.terminal
    assert policy.status=='v3_entry_locked_reference_observation_hold'


def test_native_braking_veto_prevents_practical_completion(policy,monkeypatch):
    entry(policy);monkeypatch.setattr(policy,'_gate',lambda *a:False)
    for stamp in (2.1,2.6,3.1):step(policy,stamp,[.38,0.,.03])
    assert not policy.terminal and policy.status=='v3_practical_arrival_braking_not_clear'


def test_real_occupied_body_cannot_be_accepted_as_practical_arrival(policy):
    entry(policy)
    ij=policy.grid.cells(np.array([[.55,0.]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.hit_z[tuple(ij)]=.8
    policy.grid.revision+=1
    for stamp in (2.1,2.6,3.1):step(policy,stamp,[.38,0.,.03])
    assert not policy.terminal and policy.status=='v3_practical_arrival_braking_not_clear'


def test_live_plane_veto_survives_target_lock_and_practical_profile(policy):
    entry(policy);fresh(policy,2.1,[.60,0.,0.])
    command=policy._align(frame(2.1),np.array([.38,0.,.03]),True)
    assert not command.any() and not policy.terminal
    assert policy.status=='v3_entry_locked_reference_observation_hold'


def test_reference_source_is_not_refreshed_by_practical_confirmation(policy):
    entry(policy)
    for stamp in (2.1,2.6,3.1):step(policy,stamp,[.38,0.,.03])
    assert policy.approach_reference.plan.target_time_s==1.9
    assert policy.dock_plan.target_time_s==1.9


def test_completed_trace_ends_at_actual_stop_and_excludes_unvisited_endpoint(policy):
    entry(policy)
    for stamp,x in [(2.1,.38),(2.6,.381),(3.1,.381)]:step(policy,stamp,[x,0.,.03])
    assert isinstance(policy.dock_plan,CompletedEntryTrace)
    poses,staging=policy.dock_plan.current(policy.odometry)
    assert poses[-1,0]==.381 and max(poses[:,0])==.381
    assert np.allclose(poses[0],staging)
    assert policy.practical_dock.last['nominal_endpoint_retained'] is False


def test_measured_return_trace_and_reference_reanchor_together(policy):
    entry(policy)
    for stamp in (2.1,2.6,3.1):step(policy,stamp,[.38,0.,.03])
    original=policy.dock_plan.current(policy.odometry)[0].copy()
    policy.odometry.source_pose=lambda a,q:np.asarray(q)+[1.,2.,0.]
    poses,_=policy.dock_plan.current(policy.odometry)
    assert np.allclose(poses,original+[1.,2.,0.])
    assert np.allclose(policy.approach_reference.goal(policy,.12),[1.45,2.,0.])


def test_next_goal_exit_starts_from_actual_completed_endpoint(policy,monkeypatch):
    entry(policy)
    for stamp in (2.1,2.6,3.1):step(policy,stamp,[.38,0.,.03])
    monkeypatch.setattr(policy,'reset_goal_observation',lambda c:None)
    policy.set_goal('sink')
    assert policy.phase=='exit' and policy.pending_category=='sink'
    assert policy.follower.poses[0,0]==.38
    assert max(policy.follower.poses[:,0])==.38


def test_small_heading_error_brakes_and_corrects_without_recovery(policy):
    entry(policy);reference=policy.approach_reference.plan
    command=step(policy,2.1,[.10,0.,.05])
    assert command[0]==0 and command[1]<0
    assert policy.status=='v3_entry_local_heading_correction'
    assert policy.phase=='entry' and policy.entry_replans==0
    assert policy.approach_reference.plan is reference


def test_heading_correction_keeps_hysteresis_until_original_direction_restored(policy):
    entry(policy);step(policy,2.1,[.10,0.,.05])
    command=step(policy,2.2,[.10,0.,.03])
    assert command[0]==0 and command[1]<0
    command=step(policy,2.3,[.10,0.,.015])
    assert command[0]>0 and policy.practical_dock.correct_since is None


def test_heading_correction_waits_for_applied_translation_to_stop(policy):
    entry(policy);policy.current_applied=np.array([.03,0.])
    command=step(policy,2.1,[.10,0.,.05],False)
    assert not command.any() and policy.status=='v3_entry_local_correction_braking'


def test_local_turn_still_requires_original_native_braking_certificate(policy,monkeypatch):
    entry(policy);monkeypatch.setattr(policy,'_gate',lambda *a:False)
    command=step(policy,2.1,[.10,0.,.05])
    assert not command.any() and policy.status=='v3_entry_local_correction_not_clear'
    assert policy.entry_replans==0


def test_local_heading_correction_has_bounded_time(policy):
    entry(policy);step(policy,2.1,[.10,0.,.05])
    step(policy,5.2,[.10,0.,.05])
    assert policy.phase=='recovery_brake'
    assert policy.recovery_reason=='entry_trajectory_tracking_rejected'


@pytest.mark.parametrize('pose',[[.10,0.,.12],[.10,.03,.05]])
def test_large_heading_or_lateral_error_does_not_use_small_correction(policy,pose):
    entry(policy);step(policy,2.1,pose)
    assert policy.phase=='recovery_brake'


def test_practical_geometry_uses_rotated_body_front_not_only_center(policy):
    boxes=policy.config['robot']['collision_boxes_base']
    straight=geometry([.38,0.,0.],[.45,0.,0.],.12,boxes)
    angled=geometry([.38,0.,.08],[.45,0.,0.],.12,boxes)
    assert straight['front_gap_m']==pytest.approx(.19)
    assert angled['front_gap_m']<straight['front_gap_m']


@pytest.mark.parametrize('field,value',[('front_gap_m',.101),('front_gap_m',.219),('lateral_m',.119),('yaw_error_rad',math.radians(4.9))])
def test_practical_boundary_keeps_explicit_measurement_buffer(policy,field,value):
    good=dict(front_gap_m=.16,lateral_m=.02,yaw_error_rad=.02)
    assert policy.practical_dock._inside(good)
    good[field]=value
    assert not policy.practical_dock._inside(good)


def test_missing_range_resets_partial_stopped_confirmation(policy):
    entry(policy);step(policy,2.1,[.38,0.,.03])
    assert policy.practical_dock.samples
    policy.target.fix.update(geometry_reused=True,time_s=2.6)
    policy._align(frame(2.6),np.array([.38,0.,.03]),True)
    assert policy.practical_dock.since is None and not policy.practical_dock.samples
    step(policy,3.1,[.38,0.,.03])
    assert not policy.terminal and len(policy.practical_dock.samples)==1
