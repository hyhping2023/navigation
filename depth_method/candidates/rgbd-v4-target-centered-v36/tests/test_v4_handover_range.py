"""Circle handover must allow the entire remaining short approach."""
import numpy as np
import pytest
from types import SimpleNamespace
from test_v4_target_centered import config,policy
import rgbd_v4.policy as module


def prepared(policy,monkeypatch,gap):
    pose=np.zeros(3);frame=SimpleNamespace(time_s=1.,sequence=10)
    policy.stage=3;policy.phase='entry_turn';policy.staging_observe_since=.9
    monkeypatch.setattr(policy.target,'live',lambda *a:dict(valid=True,horizontal_complete=True,
        source_age_s=0.,source_time_s=1.,source_sequence=10,center_error=0.,centering_yaw_error_rad=0.))
    monkeypatch.setattr(module,'measured_gap',lambda *a:dict(valid=True,associated_with_target=True,
        front_gap_m=gap,source_time_s=1.))
    monkeypatch.setattr(policy,'_refresh_circle',lambda:SimpleNamespace(clear=lambda q:True))
    monkeypatch.setattr(policy.travel_history,'record',lambda *a:None)
    monkeypatch.setattr(policy.travel_history,'freeze',lambda *a:None)
    policy.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:np.asarray(p))
    return frame,pose


@pytest.mark.parametrize('gap',[.60,.70,1.0])
def test_far_gap_returns_to_circle_instead_of_committing_truncated_entry(policy,monkeypatch,gap):
    frame,pose=prepared(policy,monkeypatch,gap)
    command=policy._align(frame,pose,True)
    assert not command.any() and policy.stage==2 and policy.phase=='transit'
    assert policy.dock_plan is None and not policy.entry_committed and policy.view_reposition_required
    assert policy.observation_moves==0


def test_reachable_remaining_distance_commits_once_without_precision_normal(policy,monkeypatch):
    frame,pose=prepared(policy,monkeypatch,.50)
    calls=[]
    def line(checker,start,length,maximum,margin):
        calls.append(length);return np.array([start,start+[length,0,0]])
    monkeypatch.setattr(module,'straight_entry',line)
    assert not policy._align(frame,pose,True).any()
    assert policy.phase=='entry' and policy.entry_committed and calls==pytest.approx([.3])


def test_circle_target_view_prefers_nearer_reachable_radius(policy,monkeypatch):
    monkeypatch.setattr(policy.target,'center',lambda:np.array([2.,0.,.8]))
    routes=SimpleNamespace(clear=lambda q:True,plan=lambda p,q:np.array([np.asarray(p)[:2],q]))
    monkeypatch.setattr(policy,'_planning_circle',lambda:routes)
    assert policy._select_dock(SimpleNamespace(time_s=1.),np.zeros(3))
    assert np.linalg.norm(policy.transit_path[-1]-[2.,0.])==pytest.approx(.70)
