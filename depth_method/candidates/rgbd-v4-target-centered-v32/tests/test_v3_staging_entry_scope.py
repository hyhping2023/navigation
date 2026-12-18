"""Circular transit must not require a remotely certified final entry."""
from types import SimpleNamespace
import numpy as np
from test_v3_circular_navigation import config,policy
import rgbd_v3.policy as module


def target(policy,stamp=.1):
    goal=np.array([.6,0.,0.]);fix=dict(sequence=10,time_s=stamp)
    policy.odometry.source_pose=lambda a,q:np.asarray(q)
    policy.target=SimpleNamespace(fix=fix,complete_anchor=True,confirmed=lambda t:True,
        candidate_pose=lambda distance,offset:goal.copy())
    return goal


def test_transit_to_clear_circle_does_not_require_distant_entry_clearance(policy,monkeypatch):
    target(policy)
    monkeypatch.setattr(module,'path_clear',lambda *a,**k:False)
    assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.3,0,0]))
    assert policy.transit_role=='target' and not policy.entry_committed
    assert policy.circle.clear(policy.dock_plan.staging)


def test_blocked_circle_is_still_rejected_even_when_entry_is_clear(policy,monkeypatch):
    target(policy)
    circle=policy._planning_circle();monkeypatch.setattr(circle,'clear',lambda *a,**k:False)
    monkeypatch.setattr(module,'path_clear',lambda *a,**k:True)
    assert not policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.3,0,0]))
    assert policy.dock_plan is None


def setup_staging(policy):
    target(policy);assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.3,0,0]))
    poses,staging=policy.dock_plan.current(policy.odometry)
    policy.stage=3;policy.phase='entry_turn';policy.staging_observe_since=1.
    return staging


def test_entry_waits_for_target_observed_after_staging_stop(policy):
    staging=setup_staging(policy)
    command=policy._align(SimpleNamespace(time_s=1.5),staging,True)
    assert not command.any() and not policy.entry_committed and policy.phase=='entry_turn'
    assert policy.status=='v3_staging_target_confirmation'


def test_fresh_target_cannot_override_blocked_full_rectangular_entry(policy,monkeypatch):
    staging=setup_staging(policy);policy.target.fix.update(time_s=1.4,sequence=14)
    monkeypatch.setattr(module,'path_clear',lambda *a,**k:False)
    command=policy._align(SimpleNamespace(time_s=1.5),staging,True)
    assert not command.any() and not policy.entry_committed and policy.phase=='entry_turn'
    assert policy.status=='v3_complete_entry_not_clear'


def test_fresh_target_and_clear_complete_entry_enable_motion(policy):
    staging=setup_staging(policy);policy.target.fix.update(time_s=1.4,sequence=14)
    command=policy._align(SimpleNamespace(time_s=1.5),staging,True)
    assert command[0]>0 and policy.entry_committed and policy.phase=='entry'
