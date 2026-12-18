"""Lock reliable complete sources once, then retain partial close observations."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy
from test_v3_frontal_handover import measured,frame,verify
from test_v3_approach_reference import fresh,locked


def sample(policy,stamp,goal=(.65,0.,0.),seq=None):
    if not isinstance(policy.target,SimpleNamespace):measured(policy,goal)
    target=policy.target
    target.fix.update(sequence=round(stamp*10) if seq is None else seq,time_s=stamp,
        geometry_source_time_s=stamp,geometry_source_sequence=round(stamp*10) if seq is None else seq,
        geometry_reused=False,finite_surface_validated=True,cropped=False)
    target.candidate_pose=lambda gap,lateral:np.asarray(goal)+[-(gap-.12),lateral,0.]
    policy.grid.time=stamp;policy.grid.free_at.fill(stamp)
    return target


def capture(policy):
    for stamp in (1.,1.5,2.):
        sample(policy,stamp)
        policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
    assert policy.approach_reference.active
    return policy.frontal


def test_collects_before_stopped_observation_even_while_receiver_moves(policy):
    policy.current_applied=np.array([.12,0.]);f=capture(policy)
    assert f.reference_time==2. and f.observe_since is None and f.view_attempts==0
    assert f.last['reference_capture_mode']=='stage2_first_consistent_geometry'
    assert policy.stage==2 and not policy.entry_committed


def test_one_source_repeated_does_not_make_early_lock(policy):
    sample(policy,1.)
    for stamp in (1.,1.1,1.2):policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
    assert len(policy.frontal.samples)==1 and not policy.approach_reference.active


def test_original_span_and_spread_requirements_remain(policy):
    for stamp,offset in [(1.,0.),(1.1,0.),(1.2,0.),(1.5,.08),(2.,-.08)]:
        sample(policy,stamp,(.65,offset,0.));policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
        assert not policy.approach_reference.active


def test_outlier_is_discarded_then_three_consistent_sources_lock(policy):
    values=[(1.,0.),(1.5,.20),(2.,.001),(2.5,.002),(3.,.001)]
    for index,(stamp,offset) in enumerate(values):
        sample(policy,stamp,(.65,offset,0.))
        assert policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))==(index==4)
    assert [s['time_s'] for s in policy.approach_reference.sources]==[2.,2.5,3.]


def test_new_masks_never_refresh_or_replace_locked_geometry(policy):
    capture(policy);original=policy.approach_reference.plan
    for stamp in (2.5,3.,4.):
        sample(policy,stamp,(.65,.15,.04));policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
    assert policy.approach_reference.plan is original
    assert policy.frontal.reference_time==2.


def test_complete_anchor_and_identity_are_required(policy):
    t=sample(policy,1.);t.complete_anchor=False
    assert not policy.frontal.capture_early(policy,frame(),np.zeros(3))
    t.complete_anchor=True;t.confirmed=lambda stamp:False
    assert not policy.frontal.capture_early(policy,frame(),np.zeros(3))


def test_stale_geometry_cannot_form_an_early_reference(policy):
    sample(policy,1.)
    for stamp in (4.,4.5,5.):
        policy.target.fix['time_s']=stamp
        assert not policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
    assert not policy.frontal.samples


def test_future_source_does_not_enter_lock(policy):
    sample(policy,3.);assert not policy.frontal.capture_early(policy,frame(2.),np.zeros(3))


def test_stage3_and_exit_do_not_start_collecting_new_target_reference(policy):
    sample(policy,1.);policy.stage=3;policy.phase='exit'
    assert not policy.frontal.capture_early(policy,frame(1.),np.zeros(3))
    assert not policy.frontal.samples


def test_new_task_epoch_does_not_mix_old_unlocked_sources(policy):
    for stamp in (1.,1.5):
        sample(policy,stamp);policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
    policy.epoch='different-goal'
    sample(policy,2.);assert not policy.frontal.capture_early(policy,frame(2.),np.zeros(3))
    assert [s['stamp'] for s in policy.frontal.samples]==[2.]


def test_expired_original_geometry_stops_and_requires_new_sources(policy):
    capture(policy);stamp=63.;sample(policy,stamp)
    assert not policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
    assert not policy.approach_reference.active and policy.frontal.reference is None
    assert policy.frontal.state=='view_select'
    assert policy.frontal.last['reference_discarded']=='locked_identity_changed_or_original_geometry_expired'


def test_early_lock_supersedes_uncommitted_observation_route(policy):
    policy.frontal.active=True;policy.frontal.state='observe';policy.transit_path=np.array([[0.,0.],[1.,0.]])
    capture(policy)
    assert policy.frontal.state=='select' and policy.transit_path is None
    assert not policy.frontal.command(policy,frame(2.1),np.zeros(3),False).any()
    assert policy.status=='v3_frontal_stop_before_locked_pose_selection'


def test_locked_reference_skips_complete_shape_observation(policy,monkeypatch):
    f=capture(policy);monkeypatch.setattr(f,'_select',lambda *a:True)
    f.command(policy,frame(2.1),np.zeros(3),True)
    assert f.active and f.state=='select' and f.view_attempts==0


def test_fresh_associated_plane_accepts_cropped_near_view_without_new_extent(policy):
    f=locked(policy);original=policy.approach_reference.plan
    surface=policy.target.fix['surface'].copy();normal=policy.target.fix['normal'].copy()
    policy.target.fix.update(geometry_source_time_s=-10.,geometry_reused=True,cropped=True,time_s=2.)
    source=dict(time_s=1.9,sequence=19,surface=surface,normal=normal)
    policy.target.current_support.planning_geometry=lambda *a,**k:source
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==3 and policy.entry_committed
    assert policy.approach_reference.plan is original
    assert policy.target.fix['geometry_source_time_s']==-10.


def test_old_selected_plane_cannot_use_unrelated_fresh_support_timestamp(policy):
    f=locked(policy);policy.target.fix.update(geometry_source_time_s=-10.,geometry_reused=True,time_s=2.)
    source=dict(time_s=.9,sequence=9,surface=policy.target.fix['surface'],normal=policy.target.fix['normal'])
    policy.target.current_support.planning_geometry=lambda *a,**k:source
    policy.target.current_support.source=dict(time_s=2.)
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and not policy.entry_committed


def test_missing_near_range_keeps_lock_and_holds_entry(policy):
    f=locked(policy);original=policy.approach_reference.plan
    policy.target.fix.update(geometry_reused=True)
    policy.target.current_support.planning_geometry=lambda *a,**k:None
    f.command(policy,frame(),np.zeros(3),True)
    assert not policy.entry_committed and policy.approach_reference.plan is original
    assert policy.status=='v3_frontal_locked_reference_range_hold'


def test_source_anchored_lock_follows_coordinate_correction_without_relocking(policy):
    capture(policy);original=policy.approach_reference.plan
    before=policy.approach_reference.goal(policy,.12)
    policy.odometry.source_pose=lambda a,q:np.asarray(q)+[.1,.2,0.]
    assert np.allclose(policy.approach_reference.goal(policy,.12),before+[.1,.2,0.])
    assert policy.approach_reference.plan is original and original.target_time_s==2.


def test_early_lock_never_changes_measured_obstacle_map(policy):
    before=policy.grid.occupied.copy();capture(policy)
    assert np.array_equal(before,policy.grid.occupied)
    assert not policy.approach_reference.last['writes_free_map']


def test_conflicting_plane_discards_both_references_for_reacquisition(policy):
    f=locked(policy)
    for stamp in (2.,2.5,3.):
        fresh(policy,stamp,[.65,.12,0.]);f.command(policy,frame(stamp),np.zeros(3),True)
    assert not policy.approach_reference.active and f.reference is None
    assert f.state=='view_select'


def test_early_lock_far_away_retains_fast_circle_transit(policy,monkeypatch):
    for stamp in (1.,1.5,2.):
        sample(policy,stamp,(2.,0.,0.));policy.frontal.capture_early(policy,frame(stamp),np.zeros(3))
    monkeypatch.setattr(policy,'_target_available',lambda stamp:True)
    monkeypatch.setattr(policy,'_travel',lambda *a:np.array([.12,0.]))
    monkeypatch.setattr(policy.frontal,'_select',lambda *a:pytest.fail('remote entry must not block transit'))
    command=policy.frontal.command(policy,frame(2.1),np.zeros(3),False)
    assert command[0]==.12 and not policy.frontal.active and not policy.entry_committed


def test_lock_during_observation_transit_finishes_existing_route_without_rescan(policy,monkeypatch):
    f=policy.frontal;f.active=True;f.state='view_route'
    from rgbd_v3.trajectory import DockPlan
    f.candidate=DockPlan.make(0,np.zeros(3),np.array([.3,0.,0.]),np.array([[.3,0.,0.]]),10,1.)
    route=np.array([[0.,0.],[.3,0.]]);policy.transit_path=route
    capture(policy)
    assert f.state=='view_route' and policy.transit_path is route
    monkeypatch.setattr(f,'_follow',lambda *a:(np.zeros(2),True))
    f.command(policy,frame(2.1),np.zeros(3),True)
    assert f.state=='select' and f.observe_since is None and f.view_attempts==0
