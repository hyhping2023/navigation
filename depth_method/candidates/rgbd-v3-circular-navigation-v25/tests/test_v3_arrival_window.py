"""A physically feasible endpoint inside the original window is enough."""
import math
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_circular_navigation import config,policy
from test_v3_staging_reselection import measured_target
from rgbd_v3.arrival import assess,entry_endpoints
from rgbd_v3.trajectory import entry_curve
import rgbd_v3.policy as module


@pytest.mark.parametrize('yaw',[0.,math.pi/2,-2.4])
def test_short_entry_can_reach_original_window_without_exact_center(policy,yaw):
    c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,-s],[s,c]])
    pose=np.array([0.,0.,yaw]);goal=np.r_[rotation@np.array([.14,.06]),yaw]
    measured_target(policy,goal)
    assert entry_curve(pose,goal) is None
    path=policy._prepare_local_entry(SimpleNamespace(time_s=1.5),pose)
    assert path is not None and policy.entry_committed and policy.entry_replans==0
    assert np.allclose(path[0],pose) and np.linalg.norm(path[-1,:2]-goal[:2])==pytest.approx(.06)
    assert assess(path[-1],goal,.12,.012,.025)['valid']
    assert policy.entry_selection_diagnostic['endpoint_arrival']['valid']


def test_original_center_remains_first_when_executable(policy):
    measured_target(policy,[.3,.01,0.])
    path=policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    assert np.allclose(path[-1],[.3,.01,0.])


def test_all_window_endpoints_keep_original_tracking_reserve():
    goal=np.array([.14,.2,0.]);proposals=entry_endpoints(np.zeros(3),goal,.12,.012,.025)
    assert len(proposals)==3
    assert all(assess(p,goal,.12,.012,.025)['valid'] for p in proposals)
    assert max(abs(p[1]-.2) for p in proposals)<=.068
    assert not assess([.14,.131,0.],goal,.12,.012,.025)['valid']


@pytest.mark.parametrize('bad',[float('nan'),float('inf')])
def test_invalid_pose_does_not_generate_window_candidates(bad):
    assert entry_endpoints([bad,0.,0.],[.14,.06,0.],.12,.012,.025)==[]


def test_window_never_overrides_measured_collision(policy,monkeypatch):
    measured_target(policy,[.14,.06,0.]);seen=[]
    def blocked(checker,path,margin):seen.append(path.copy());return False
    monkeypatch.setattr(module,'path_clear',blocked)
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3)) is None
    assert seen and not policy.entry_committed


def test_window_entry_still_requires_native_braking_gate(policy,monkeypatch):
    measured_target(policy,[.14,.06,0.]);policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    monkeypatch.setattr(policy,'_gate',lambda *a:False)
    assert not policy._align(SimpleNamespace(time_s=1.6),np.zeros(3),True).any()
    assert policy.phase=='recovery_brake' and policy.recovery_reason=='entry_tracking_or_map_changed'


def test_unreachable_window_still_obeys_reselection_budget(policy):
    measured_target(policy,[.14,.16,0.]);policy.entry_replans=2
    assert policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3)) is None
    assert not policy.entry_committed and policy.terminal
    assert policy.status=='v3_entry_replan_budget_exhausted'


def test_target_change_outside_original_window_still_recovers(policy):
    measured_target(policy,[.14,.06,0.]);policy._prepare_local_entry(SimpleNamespace(time_s=1.5),np.zeros(3))
    old=policy.target.candidate_pose
    policy.target.candidate_pose=lambda *a:old(*a)+np.array([0.,.02,0.])
    assert not policy._align(SimpleNamespace(time_s=1.6),np.zeros(3),True).any()
    assert policy.phase=='recovery_brake' and not policy.entry_target_assessment['valid']
