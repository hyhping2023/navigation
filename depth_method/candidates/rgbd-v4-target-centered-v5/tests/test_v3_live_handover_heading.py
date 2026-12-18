"""Use the live target reference without altering committed entries or gates."""
from types import SimpleNamespace
import numpy as np
from test_v3_bearing_and_pivot import policy


def setup(policy,goal_yaw):
    policy.stage=3;policy.phase='entry_turn';policy.staging_observe_since=1.
    path=np.array([[0.,0.,.2],[.1,0.,.2]])
    policy.dock_plan=SimpleNamespace(current=lambda slam:(path,path[0]))
    policy.target.fix=dict(time_s=1.9,finite_surface_validated=True)
    policy.target.complete_anchor=True
    policy.target.goal=lambda:np.array([.1,0.,goal_yaw])
    policy._gate=lambda *args:True
    return path


def test_current_target_heading_preempts_opposite_old_staging_heading(policy):
    setup(policy,-.1)
    cmd=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert cmd[0]==0 and cmd[1]<0
    assert policy.staging_heading_diagnostic['source']=='current_target_goal'
    assert policy.staging_observe_since is None


def test_stale_target_cannot_supply_a_new_handover_reference(policy):
    setup(policy,-.1);policy.target.fix['time_s']=-100.
    cmd=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert cmd[1]>0 and policy.staging_heading_diagnostic['source']=='staging_proposal'


def test_current_reference_still_requires_original_stopped_pivot_gate(policy):
    setup(policy,-.1);policy.odometry.navigation_pivot_diagnostic=dict(enabled=False)
    cmd=policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert not cmd.any() and policy.status=='v3_wait_for_settled_pivot_reference'


def test_alignment_does_not_publish_or_execute_an_uncommitted_entry(policy):
    path=setup(policy,-.1);policy.entry_committed=False
    policy._align(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert not policy.entry_committed and np.array_equal(policy.dock_plan.current(None)[0],path)
