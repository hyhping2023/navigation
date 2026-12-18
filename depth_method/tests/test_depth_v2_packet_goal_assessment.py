"""Packet reporting cannot repeat or replace a current decision's goal selection."""
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_docking3d import DockingCandidates
from femto_dev.stage2_nav3d import Nav3DPolicy
from rgbd_v2.policy import DepthV2Policy, _RecordedDockingCandidates


def policy(enabled=True,generation=1,before=0):
    p=DepthV2Policy.__new__(DepthV2Policy)
    p.packet_assessment_reuse=enabled;p.packet_assessment_generation=before
    p.packet_assessment_reused=False
    p.goal_assessment=dict(status='certified_endpoint',goal_se2=[1.,2.,.3],map_revision=7)
    p.target=SimpleNamespace(selected_parameters=(.12,.05));p.checker=object()
    p.grid=SimpleNamespace(current_pose=np.zeros(3))
    calls=[]
    def assess(tracker,checker,pose):
        calls.append((tracker,checker,pose.copy()))
        tracker.selected_parameters=(.12,0.)
        return dict(status='pending_depth_evidence',map_revision=8),np.ones(3)
    p.docking_candidates=SimpleNamespace(assessment_generation=generation,assess=assess)
    return p,calls


def test_reporting_keeps_the_connected_goal_selected_for_the_actual_decision():
    p,calls=policy()
    result=p._packet_goal_assessment(True)
    assert result is p.goal_assessment and result['map_revision']==7
    assert not calls and p.target.selected_parameters==(.12,.05)
    assert p.packet_assessment_reused


@pytest.mark.parametrize('enabled,generation,before',[(False,1,0),(True,1,1),(True,0,None)])
def test_no_reuse_from_a_previous_frame_or_an_implicit_profile(enabled,generation,before):
    p,calls=policy(enabled,generation,before)
    result=p._packet_goal_assessment(True)
    assert len(calls)==1 and result['status']=='pending_depth_evidence'
    assert not p.packet_assessment_reused


def test_tracking_loss_never_reports_a_current_certified_endpoint():
    p,calls=policy()
    assert p._packet_goal_assessment(False)['status']=='tracking_unavailable'
    assert not calls and not p.packet_assessment_reused


def test_control_queries_are_never_cached_even_for_identical_inputs(monkeypatch):
    results=[dict(status='pending_depth_evidence'),dict(status='certified_endpoint')]
    calls=[]
    def assess(self,tracker,checker,pose):
        calls.append(1)
        return results[len(calls)-1],pose.copy()
    monkeypatch.setattr(DockingCandidates,'assess',assess)
    recorder=_RecordedDockingCandidates({'development':{'stage2_navigation':{'docking':{}}}})
    pose=np.zeros(3)
    assert recorder.assess(None,None,pose)[0]['status']=='pending_depth_evidence'
    assert recorder.assess(None,None,pose)[0]['status']=='certified_endpoint'
    assert recorder.assessment_generation==2 and len(calls)==2


def test_default_policy_retains_the_original_fresh_diagnostic_query():
    p,calls=policy(False)
    assert Nav3DPolicy._packet_goal_assessment(p,True)['map_revision']==8
    assert len(calls)==1 and p.target.selected_parameters==(.12,0.)
