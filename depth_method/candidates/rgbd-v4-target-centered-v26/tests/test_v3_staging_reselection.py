"""Fresh target geometry may revise a handover, without relaxing clearance."""
from types import SimpleNamespace
import math
import numpy as np
from test_v3_circular_navigation import config,policy
from rgbd_v3.trajectory import transit_command
from rgbdnav.planning import advance
import rgbd_v3.policy as module


def measured_target(policy,goal):
    goal=np.asarray(goal,float)
    def candidate(gap,offset):
        q=goal.copy();q[:2]-=(gap-.12)*np.array([math.cos(q[2]),math.sin(q[2])]);return q
    policy.target=SimpleNamespace(fix=dict(sequence=14,time_s=1.4),complete_anchor=True,
        candidate_pose=candidate,confirmed=lambda t:True)
    policy.odometry.source_pose=lambda a,q:np.asarray(q)
    policy.stage=3;policy.phase='entry_turn';policy.staging_observe_since=1.


def test_short_lateral_entry_reselects_circle_without_committing_or_reverse(policy):
    pose=np.array([0.,0.,0.]);measured_target(policy,[.14,.16,0.])
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),pose) is None
    assert policy.stage==2 and policy.phase=='transit' and policy.local_staging_reposition
    assert policy.entry_replans==1 and not policy.entry_committed
    assert policy.circle.clear(policy.dock_plan.staging)
    assert module.path_clear(policy.checker,policy.dock_plan.poses,.015)
    assert not policy._reverse_command_allowed(np.array([-.01,0]))


def test_blocked_closer_goal_can_select_original_strict_range_standoff(policy,monkeypatch):
    measured_target(policy,[.2,0.,0.])
    original=module.path_clear
    monkeypatch.setattr(module,'path_clear',lambda c,p,m:bool(p[-1,0]<=.180001 and original(c,p,m)))
    path=policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    assert path is not None and policy.entry_committed
    assert policy.selected_standoff==.14 and policy.entry_replans==0
    assert np.allclose(path[-1],[.18,0,0])


def test_reselection_never_overrides_measured_obstacles(policy,monkeypatch):
    measured_target(policy,[.14,.16,0.]);monkeypatch.setattr(module,'path_clear',lambda *a:False)
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3)) is None
    assert not policy.entry_committed and policy.stage==3 and policy.entry_replans==0
    assert policy.entry_selection_diagnostic['result']=='no_certified_reposition_and_entry'


def test_reselection_requires_circular_route_even_if_entry_clear(policy,monkeypatch):
    measured_target(policy,[.14,.16,0.]);circle=policy._planning_circle()
    monkeypatch.setattr(circle,'plan',lambda *a:None)
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3)) is None
    assert policy.stage==3 and not policy.entry_committed


def test_reselection_budget_does_not_loop_forever(policy):
    measured_target(policy,[.14,.16,0.]);policy.entry_replans=2
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3)) is None
    assert policy.terminal and policy.status=='v3_entry_replan_budget_exhausted'


def test_reposition_arrival_requires_fresh_stopped_target_before_commit(policy):
    measured_target(policy,[.14,.16,0.]);policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    staging=policy.dock_plan.staging.copy()
    assert not policy._travel(SimpleNamespace(time_s=1.6),staging,True).any()
    assert policy.phase=='entry_turn' and policy.staging_observe_since is None
    assert not policy._align(SimpleNamespace(time_s=1.7),staging,True).any()
    assert not policy._align(SimpleNamespace(time_s=2.1),staging,True).any()
    assert not policy.entry_committed
    policy.target.fix.update(time_s=2.,sequence=20)
    assert policy._align(SimpleNamespace(time_s=2.2),staging,True)[0]>0
    assert policy.entry_committed and not policy.local_staging_reposition


def test_reposition_path_revalidation_retains_measured_staging_proposal(policy,monkeypatch):
    measured_target(policy,[.14,.16,0.]);policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    plan=policy.dock_plan;policy.transit_path=None
    monkeypatch.setattr(policy,'_select_dock',lambda *a:(_ for _ in ()).throw(AssertionError('remote reselection')))
    policy._travel(SimpleNamespace(time_s=2.),np.zeros(3),True)
    assert policy.dock_plan is plan and policy.local_staging_reposition


def test_precise_circular_reposition_converges_with_initial_lateral_error():
    pose=np.array([0.,.025,0.]);path=np.array([[0.,0.],[.15,0.]])
    for _ in range(500):
        command,done=transit_command(pose,path,.15,endpoint_tolerance=.012)
        assert command[0]>=0
        if done:break
        pose=advance(pose,command,.1)
    assert done and np.linalg.norm(pose[:2]-path[-1])<=.012


def test_commit_uses_actual_heading_instead_of_proposal_tangent(policy):
    measured_target(policy,[.25,0.,0.]);pose=np.array([0.,0.,.015])
    curve=policy._prepare_local_entry(SimpleNamespace(time_s=1.5),pose)
    assert curve is not None and np.allclose(curve[0],pose)


def test_selected_standoff_does_not_create_spurious_post_commit_target_shift(policy):
    measured_target(policy,[.25,0.,0.]);policy.selected_standoff=.16
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3)) is not None
    command=policy._align(SimpleNamespace(time_s=1.6),np.zeros(3),True)
    assert command[0]>0 and policy.phase=='entry' and policy.entry_replans==0
