"""Actual stopped source accumulation precedes motion along a changed heading."""
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import Nav3DPolicy
from rgbd_v2.directional_hold import DirectionalEvidenceHold
from rgbd_v2.policy import DepthV2Policy


def state():return DirectionalEvidenceHold(dict(heading_change_rad=.35,stationary_span_s=.2,maximum_s=2.))


def test_three_distinct_stopped_sources_need_the_registered_time_span():
    h=state();h.begin(np.zeros(3),0.,0)
    assert not h.observe(np.zeros(3),0.,0,True,0)
    assert not h.observe(np.zeros(3),.1,1,True,0)
    assert h.observe(np.zeros(3),.2,2,True,0)
    assert h.last['complete'] and h.last['stopped_source_sequences']==[0,1,2]
    assert not h.last['motion_authority'] and not h.last['free_map_written']


def test_repeated_source_ids_cannot_make_a_measured_observation():
    h=state();h.begin(np.zeros(3),0.,0)
    for stamp in [0.,.1,.2,.3]:assert not h.observe(np.zeros(3),stamp,0,True,0)
    assert h.sources==[0]


@pytest.mark.parametrize('change',[[.03,0,0],[0,0,.05]])
def test_measured_pose_change_requires_new_stationary_sources(change):
    h=state();h.begin(np.zeros(3),0.,0);h.observe(np.zeros(3),0.,0,True,0)
    assert not h.observe(np.array(change),.1,1,True,0) and not h.sources
    assert not h.observe(np.array(change),.2,2,True,0)
    assert not h.observe(np.array(change),.3,3,True,0)
    assert h.observe(np.array(change),.4,4,True,0)


def test_motion_or_geometry_change_cannot_continue_old_source_coverage():
    for stopped,epoch in [(False,0),(True,1)]:
        h=state();h.begin(np.zeros(3),0.,0);h.observe(np.zeros(3),0.,0,True,0)
        assert not h.observe(np.zeros(3),.2,1,stopped,epoch)
        assert not h.sources and h.started==0.


def test_timeout_stops_without_resetting_the_existing_observation_budget():
    h=state();h.begin(np.zeros(3),0.,0)
    assert h.observe(np.zeros(3),2.,20,False,1)
    assert h.failure=='directional_observation_timeout' and not h.last['complete']


def policy(monkeypatch):
    p=DepthV2Policy.__new__(DepthV2Policy);p.directional_hold=state();p.stage=2;p.terminal=False
    p.grid=SimpleNamespace(geometry_epoch=0);p.settings=dict(views=dict(total_budget_s=45.,maximum_views=12))
    p.view_count=1;p.view_total_s=10.;p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,pose:pose.copy())
    p.desired=np.array([.06,0.]);p.gate_passes=True;p.base_queries=0
    def travel(self,frame,pose,stopped):
        self.base_queries+=1
        return self.desired.copy() if self.gate_passes else np.zeros(2)
    monkeypatch.setattr(Nav3DPolicy,'_travel',travel)
    return p


def step(p,seq,pose=None,stopped=True):
    return p._regular_travel(SimpleNamespace(time_s=seq*.1,sequence=seq),np.zeros(3) if pose is None else np.asarray(pose),stopped)


def test_hold_resumes_fresh_motion_query_rather_than_the_previous_command(monkeypatch):
    p=policy(monkeypatch)
    assert not step(p,0).any() and p.view_count==2
    assert not step(p,1).any() and not step(p,2).any()
    assert p.base_queries==1 and p.view_total_s==pytest.approx(10.2)
    p.desired=np.array([.12,0.]);assert np.allclose(step(p,3),[.12,0.])
    assert p.base_queries==2 and p.view_count==2


def test_completed_observation_cannot_override_a_new_motion_rejection(monkeypatch):
    p=policy(monkeypatch)
    for seq in range(3):assert not step(p,seq).any()
    p.gate_passes=False
    assert not step(p,3).any() and p.base_queries==2 and not p.terminal


@pytest.mark.parametrize('used_views,elapsed',[(12,0.),(1,44.)])
def test_existing_view_and_time_limits_still_stop_the_request(monkeypatch,used_views,elapsed):
    p=policy(monkeypatch);p.view_count=used_views;p.view_total_s=elapsed
    assert not step(p,0).any() and p.terminal and not p.directional_hold.active
    assert p.view_count==used_views and p.view_total_s==elapsed


def test_continuous_curves_do_not_spend_a_new_observation_for_every_small_turn(monkeypatch):
    p=policy(monkeypatch);p.directional_hold.remember(np.zeros(3),0)
    for seq in range(12):assert step(p,seq,[0,0,seq*.04])[0]>0
    assert p.view_count==1
    assert not step(p,12,[0,0,1.1]).any() and p.directional_hold.active


def test_heading_turn_is_held_before_the_following_translation(monkeypatch):
    p=policy(monkeypatch);p.directional_hold.remember(np.zeros(3),0);p.desired=np.array([0.,.25])
    assert np.allclose(step(p,0,[0,0,.8]),[0.,.25]) and p.view_count==1
    p.desired=np.array([.06,0.])
    assert not step(p,1,[0,0,.8]).any() and p.view_count==2


def test_global_map_reexpression_does_not_invent_a_physical_heading_change(monkeypatch):
    p=policy(monkeypatch);p.directional_hold.remember(np.zeros(3),0)
    p.odometry.source_pose=lambda anchor,pose:pose+np.array([.3,-.2,.7])
    assert step(p,0,[.3,-.2,.7])[0]>0 and p.view_count==1
