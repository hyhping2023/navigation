"""Recovering a route must not silently replace its static target reference."""
from types import SimpleNamespace
import numpy as np
from test_v3_bearing_and_pivot import policy
from test_v3_approach_reference import locked, fresh
from test_v3_frontal_handover import frame
from test_v3_candidate_inspection import candidate


def recover(policy,reason='entry_trajectory_tracking_rejected'):
    locked(policy);policy.recovery_exit=True;policy.recovery_reason=reason
    original=policy.approach_reference.plan
    policy._complete_exit()
    return original


def test_tracking_recovery_retains_same_geometry_id_and_original_sources(policy):
    original=recover(policy)
    assert policy.approach_reference.active and policy.approach_reference.plan is original
    assert policy.frontal.reference is original and policy.frontal.state=='select'
    assert policy.approach_reference.sources[0]['time_s']==1.


def test_obstacle_route_recovery_also_retains_target_but_discards_old_route(policy):
    original=recover(policy,'entry_remaining_map_changed')
    assert policy.approach_reference.plan is original
    assert policy.transit_path is None and policy.dock_plan is None and not policy.entry_committed


def test_confirmed_target_contradiction_does_not_retain_reference(policy):
    recover(policy,'locked_reference_confirmed_contradiction')
    assert not policy.approach_reference.active and policy.frontal.reference is None


def test_expired_reference_is_not_revived_by_tracking_recovery(policy):
    locked(policy);policy.grid.time=80.;policy.recovery_exit=True
    policy.recovery_reason='entry_trajectory_tracking_rejected';policy._complete_exit()
    assert not policy.approach_reference.active


def test_different_task_epoch_cannot_inherit_reference(policy):
    locked(policy);policy.epoch='new-task';policy.recovery_exit=True
    policy.recovery_reason='entry_remaining_map_changed';policy._complete_exit()
    assert not policy.approach_reference.active


def test_retained_reference_can_replan_after_20s_without_relabeling_geometry(policy):
    original=recover(policy);policy.grid.time=22.;policy.grid.free_at.fill(22.)
    fresh(policy,22.,[.45,.1,0.])
    policy.frontal.command(policy,frame(22.),np.zeros(3),True)
    assert policy.frontal.state=='pose_route' and policy.approach_reference.plan is original
    assert original.target_time_s==1.9


def test_clearance_cap_is_applied_before_one_original_native_certificate(policy,monkeypatch):
    from rgbd_v3 import policy as pm, candidate_inspection as cm
    candidate(policy)
    policy.candidate_inspection.epoch=policy.epoch;policy.candidate_inspection.started=1.
    policy.candidate_inspection.phase='move';policy.transit_role='candidate_observation'
    policy.transit_path=np.array([[0.,0.],[.3,0.]])
    monkeypatch.setattr(pm,'margin',lambda *a:.06);monkeypatch.setattr(cm,'margin',lambda *a:.06)
    command=policy._travel(frame(),np.zeros(3),True)
    assert command[0]==.08 and policy.lease_evaluations==1
    assert policy._lease_safe(np.zeros(3),np.zeros(2),command) and policy.lease_evaluations==1
