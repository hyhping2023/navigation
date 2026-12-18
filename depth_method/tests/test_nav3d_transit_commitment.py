"""Finish a measured transit while retaining fresh target and safety priority."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from test_stage2_bearings import setup,observe


def underway():
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_r56.json')
    c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:np.asarray(q).copy())
    p.exploration_departure=dict(anchor_id=0,goal=[0.,.408,np.pi/2],heading_prepared=True)
    p.route_goal=np.array([0.,.408,np.pi/2])
    p.route=dict(path=[[0.,.25,np.pi/2],[0.,.408,np.pi/2]],commands=[[.12,0.]],
        complete=True,map_revision=0,progress_m=.158,requires_goal_yaw=False,proposal_only=False)
    return p,np.array([0.,.25,np.pi/2]),SimpleNamespace(time_s=1.,sequence=10)


def test_generic_support_cannot_replace_an_underway_measured_transit(monkeypatch):
    p,pose,frame=underway();before=p.grid.revision
    monkeypatch.setattr(p,'_choose_support_task',lambda *a:(_ for _ in ()).throw(AssertionError('Premature support selection')))
    assert p._semantic_search_guidance(frame,pose,True) is None
    assert p.exploration_departure['goal']==[0.,.408,np.pi/2]
    assert p.grid.revision==before and p.target.fix is None and not p.target.complete_anchor


def test_arrival_or_rejected_route_releases_generic_support_selection(monkeypatch):
    for mode in ['arrived','rejected','no_route']:
        p,pose,frame=underway();calls=[]
        if mode=='arrived':pose[:2]=[0.,.37]
        elif mode=='rejected':p.route['proposal_invalidated']=True
        else:p.route=None
        monkeypatch.setattr(p,'_choose_support_task',lambda *a:calls.append(True))
        assert p._semantic_search_guidance(frame,pose,True) is None and calls==[True]


def test_fresh_repeated_target_bearing_keeps_priority_over_transit(monkeypatch):
    p,pose,frame=underway();_,g,m,rgb,d=setup();p.target_bearings=m
    observe(m,rgb,d,.5,5);observe(m,rgb,d,1.,10)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    guidance=p._semantic_search_guidance(frame,np.zeros(3),True)
    assert guidance is not None and guidance['role']=='semantic_support_heading'
    assert p.semantic_search_state['purpose']=='inspect_current_cropped_target'
    assert p.exploration_departure is None and p.target.fix is None


def test_committed_intent_cannot_authorize_a_blocked_current_prefix(monkeypatch):
    p,pose,frame=underway();attempts=[]
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:dict(path=[pose.tolist()],commands=[],
        complete=False,progress_m=0.,map_revision=p.grid.revision,requires_goal_yaw=False,
        blocker=dict(reason='unobserved_new_3d_body_volume'),exit_reason='frontier_exhausted'))
    monkeypatch.setattr(p,'_certified_incremental_prefix',lambda *a:None)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:attempts.append(a[4]) or np.zeros(2))
    command=p._travel(frame,pose,True)
    assert not command.any() and attempts==['route_evidence_boundary']
