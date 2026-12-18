"""Unknown next goals receive bounded local observation before exploration."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.operable import OperablePolicy
from rgbd_v4.goal_scan import NextGoalScan
import rgbd_v4.goal_scan as module


def atlas(stamp=1.,scores=(.1,.2,.4)):
    return SimpleNamespace(views=[dict(scores=dict(sink=np.array(scores)),time_s=stamp,sequence=10,
        anchor=0,pose=np.zeros(3))],directions=lambda yaw:np.array([yaw+.3,yaw,yaw-.3]))


SLAM=SimpleNamespace(source_pose=lambda a,p:p)


def test_recent_right_context_selects_clockwise_observation():
    scan=NextGoalScan(24.)
    command=scan.command(np.zeros(3),1.,'sink',atlas(),SLAM,.4)
    assert command[0]==0 and command[1]==-.4 and scan.source_sequence==10


def test_recent_left_context_selects_counterclockwise_observation():
    scan=NextGoalScan(24.)
    assert scan.command(np.zeros(3),1.,'sink',atlas(scores=(.5,.2,.1)),SLAM,.4)[1]==.4


def test_old_context_does_not_pose_as_current_view():
    scan=NextGoalScan(24.)
    scan.command(np.zeros(3),10.,'sink',atlas(),SLAM,.4)
    assert scan.source_sequence is None and scan.source_time_s is None


def test_commanded_rotation_is_not_measured_progress():
    scan=NextGoalScan(24.)
    scan.command(np.zeros(3),1.,'sink',atlas(),SLAM,.4)
    out=scan.command(np.zeros(3),25.,'sink',atlas(),SLAM,.4)
    assert scan.completed and scan.swept_rad==0 and not out.any()


def test_complete_measured_turn_ends_scan_without_translation():
    scan=NextGoalScan(24.)
    for i in range(64):
        out=scan.command(np.array([0.,0.,-.1*i]),1.+.25*i,'sink',atlas(),SLAM,.4)
        assert out[0]==0
    assert scan.completed and not out.any() and scan.swept_rad>=2*np.pi


@pytest.fixture
def policy(monkeypatch):
    import sys
    for n in REMOVED_MODULES:monkeypatch.delitem(sys.modules,n,raising=False)
    c=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v13.json')
    p=OperablePolicy(c,'board');p.stage=2;p.phase='transit'
    assert p.handover_scan is None
    p.reset_goal_observation('sink')
    yield p
    p.shutdown()


def test_new_goal_keeps_map_and_pose_and_starts_scan(policy):
    grid=policy.grid;pose=policy.odometry.pose.copy();epoch=policy.epoch
    policy.reset_goal_observation('fridge')
    assert policy.handover_scan is not None and policy.grid is grid
    assert np.array_equal(policy.odometry.pose,pose) and policy.epoch!=epoch


def test_metric_goal_cancels_scan_immediately(policy,monkeypatch):
    monkeypatch.setattr(policy,'_target_available',lambda t:True)
    assert policy._next_goal_observation(SimpleNamespace(time_s=1.),np.zeros(3)) is None
    assert policy.handover_scan is None


def test_consistent_certified_bearing_route_can_preempt_scan(policy,monkeypatch):
    monkeypatch.setattr(policy,'_target_available',lambda t:False)
    monkeypatch.setattr(policy.bearing_guide,'recent',lambda *a:[{},{}])
    monkeypatch.setattr(policy,'_select_bearing_observation',lambda *a:True)
    assert policy._next_goal_observation(SimpleNamespace(time_s=1.),np.zeros(3)) is None
    assert policy.handover_scan is None


def test_scan_requests_never_translate_and_still_need_motion_gate(policy,monkeypatch):
    monkeypatch.setattr(policy,'_target_available',lambda t:False)
    monkeypatch.setattr(policy,'_waiting_for_pivot_reference',lambda q:False)
    seen=[]
    monkeypatch.setattr(policy,'_gate',lambda pose,q:seen.append(q.copy()) or False)
    out=policy._next_goal_observation(SimpleNamespace(time_s=1.),np.zeros(3))
    assert not out.any() and len(seen)==1 and seen[0][0]==0
    assert abs(seen[0][1])<=.4 and policy.target.fix is None


def test_unready_pivot_cannot_emit_scan_motion(policy,monkeypatch):
    monkeypatch.setattr(policy,'_target_available',lambda t:False)
    monkeypatch.setattr(policy,'_waiting_for_pivot_reference',lambda q:True)
    monkeypatch.setattr(policy,'_gate',lambda *a:pytest.fail('Unready pivot must wait'))
    assert not policy._next_goal_observation(SimpleNamespace(time_s=1.),np.zeros(3)).any()


def test_confirmed_handover_uses_existing_executed_return_selection(policy,monkeypatch):
    from rgbd_v3.policy import CircularNavigationPolicy
    policy.terminal=True;policy.status='arrived_rgbd_confirmed';policy.dock_plan=object()
    calls=[]
    monkeypatch.setattr(CircularNavigationPolicy,'set_goal',lambda p,c:calls.append(c))
    policy.set_goal('fridge')
    assert calls==['fridge']
