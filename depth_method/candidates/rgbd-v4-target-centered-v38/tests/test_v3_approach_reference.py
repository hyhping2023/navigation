"""A static approach owns its destination while live observations retain vetoes."""
from types import SimpleNamespace
import math
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy
from test_v3_frontal_handover import verify, frame
from rgbd_v3.transit_following import speed_cap


def locked(policy):
    f = verify(policy)
    policy.target.current_support.planning_geometry = lambda fix, include_extent=True:None
    policy.approach_reference.capture(policy, f.reference,
        [dict(sequence=10,time_s=1.),dict(sequence=15,time_s=1.5),dict(sequence=19,time_s=1.9)])
    fresh(policy,1.9,[.45,0.,0.])
    return f


def fresh(policy, stamp, goal):
    policy.target.fix.update(time_s=stamp,sequence=round(stamp*10),geometry_source_time_s=stamp,
                             geometry_source_sequence=round(stamp*10),geometry_reused=False)
    policy.target.candidate_pose=lambda gap,lateral:np.asarray(goal)+[-(gap-.12),lateral,0.]
    normal=-np.array([math.cos(goal[2]),math.sin(goal[2])])
    front=max(b['center'][0]+b['size'][0]/2 for b in policy.config['robot']['collision_boxes_base'])
    surface=np.r_[np.asarray(goal)[:2]-normal*(front+.12),.83]
    policy.target.fix.update(surface=surface,normal=normal)


def test_new_visible_midpoint_does_not_move_committed_goal(policy):
    f=locked(policy);before=policy.approach_reference.goal(policy,.12).copy()
    fresh(policy,1.9,[.45,.12,0.])
    allowed,conflict=policy.approach_reference.check(policy,frame(),before)
    assert allowed and not conflict
    assert np.array_equal(before,policy.approach_reference.goal(policy,.12))
    assert policy.approach_reference.last['ignored_tangent_update_m']==pytest.approx(.12)


def test_stage2_uses_locked_heading_instead_of_new_mask_heading(policy):
    f=locked(policy);fresh(policy,1.9,[.45,.08,.01])
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==3 and policy.phase=='entry'
    poses,_=policy.dock_plan.current(policy.odometry)
    assert np.ptp(poses[:,1])==0 and np.ptp(poses[:,2])==0


def test_stage3_continues_one_path_despite_visible_tangent_midpoint_change(policy):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    identity=policy.dock_plan.identifier
    fresh(policy,2.,[.45,.12,0.])
    command=policy._align(frame(2.1),np.zeros(3),True)
    assert command[0]>0 and policy.phase=='entry'
    assert policy.dock_plan.identifier==identity
    assert policy.entry_target_assessment['valid']


def test_current_plane_contradiction_stops_immediately_but_one_sample_does_not_unlock(policy):
    locked(policy);fresh(policy,2.,[.60,.2,0.])
    allowed,conflict=policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))
    assert not allowed and not conflict
    assert policy.approach_reference.active


def test_three_independent_consistent_plane_contradictions_require_reobservation(policy):
    locked(policy)
    for i,stamp in enumerate([2.,2.5,3.]):
        fresh(policy,stamp,[.60,.12,0.])
        allowed,conflict=policy.approach_reference.check(policy,frame(stamp),np.array([.45,0.,0.]))
        assert not allowed and conflict==(i==2)


def test_repeated_same_plane_source_cannot_confirm_motion(policy):
    locked(policy);fresh(policy,2.,[.60,0.,0.])
    for stamp in [2.,2.5,3.]:
        assert policy.approach_reference.check(policy,frame(stamp),np.array([.45,0.,0.]))==(False,False)
    assert len(policy.approach_reference.pending)==1


def test_good_range_after_one_bad_frame_clears_pending_conflict(policy):
    locked(policy);fresh(policy,2.,[.60,0.,0.])
    policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))
    fresh(policy,2.5,[.45,.15,0.])
    assert policy.approach_reference.check(policy,frame(2.5),np.array([.45,0.,0.]))==(True,False)
    assert not policy.approach_reference.pending


def test_identity_confirmation_cannot_refresh_original_lock_age(policy):
    locked(policy);policy.target.fix['time_s']=80.
    assert policy.approach_reference.check(policy,frame(80.),np.array([.45,0.,0.]))==(False,True)
    assert policy.approach_reference.plan.target_time_s==1.9
    assert policy.approach_reference.sources[0]['time_s']==1.


def test_no_fresh_depth_holds_even_with_current_semantic_identity(policy):
    locked(policy);policy.target.fix.update(geometry_reused=True,time_s=2.)
    assert policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))==(False,False)
    assert policy.approach_reference.last['reason']=='await_fresh_identity_and_range'


def test_wrong_task_epoch_invalidates_reference(policy):
    locked(policy);policy.epoch='different-epoch'
    assert policy.approach_reference.check(policy,frame(),np.array([.45,0.,0.]))==(False,True)


def test_keyframe_correction_moves_reference_and_committed_path_together(policy):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    original_time=policy.approach_reference.plan.target_time_s
    policy.odometry.source_pose=lambda a,q:np.array([1.,2.,math.pi/2])
    goal=policy.approach_reference.goal(policy,.12)
    poses,_=policy.dock_plan.current(policy.odometry)
    assert np.allclose(goal,[1.,2.45,math.pi/2])
    assert np.allclose(poses[-1],goal)
    assert policy.approach_reference.plan.target_time_s==original_time


def test_locked_target_never_overrides_new_actual_obstacle(policy):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    ij=policy.grid.cells(np.array([[.70,0.]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.hit_z[tuple(ij)]=.8;policy.grid.revision+=1
    policy.target.fix['sequence']=20
    assert not policy._align(frame(2.1),np.zeros(3),True).any()
    assert policy.phase=='recovery_brake'
    assert policy.recovery_reason=='entry_remaining_map_changed'
    assert policy.entry_stop_diagnostic['kind']=='remaining_path_collision_or_unknown'


def test_tracking_rejection_has_separate_cause(policy,monkeypatch):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    policy.entry_target_checked_sequence=policy.target.fix['sequence']
    monkeypatch.setattr(policy.follower,'command',lambda *a,**k:(np.zeros(2),False))
    policy.follower.last=dict(reason='trajectory_deviation',distance_m=.05)
    policy._align(frame(2.1),np.zeros(3),True)
    assert policy.recovery_reason=='entry_trajectory_tracking_rejected'
    assert policy.entry_stop_diagnostic['follower']['reason']=='trajectory_deviation'


def test_motion_rejection_has_separate_cause(policy,monkeypatch):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    policy.entry_target_checked_sequence=policy.target.fix['sequence']
    monkeypatch.setattr(policy,'_gate',lambda *a:False)
    policy._align(frame(2.1),np.zeros(3),True)
    assert policy.recovery_reason=='entry_motion_collision_or_unknown'
    assert policy.entry_stop_diagnostic['kind']=='motion_collision_or_unknown'


def test_arrival_requires_current_plane_even_at_locked_endpoint(policy):
    f=locked(policy);f.command(policy,frame(),np.zeros(3),True)
    fresh(policy,2.,[.60,0.,0.])
    assert not policy._align(frame(2.1),np.array([.45,0.,0.]),True).any()
    assert not policy.terminal and policy.status=='v3_entry_locked_reference_observation_hold'


def test_goal_exit_clears_previous_approach_reference(policy):
    locked(policy);policy._complete_exit()
    assert not policy.approach_reference.active


def test_candidate_inspection_cannot_bypass_same_clearance_speed_cap(policy,monkeypatch):
    from rgbd_v3 import policy as module
    monkeypatch.setattr(module,'margin',lambda *a:.06)
    monkeypatch.setattr(policy.candidate_inspection,'command',lambda *a:np.array([.12,0.]))
    policy.target.fix=None
    command=policy._travel(frame(),np.zeros(3),True)
    assert command[0]==speed_cap(.06,.12,policy.v3['clearance_following'])==.08
    assert policy._lease_safe(np.zeros(3),np.zeros(2),command)
