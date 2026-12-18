"""An initially certified turn retains intent, never stale motion authority."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d


def setup_heading(monkeypatch):
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_r57.json')
    c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2
    p.semantic_search_state=dict(mode='advance_heading',started=1.,anchor_id=0,
        goal=[.5,0.,-1.],purpose='inspect_measured_support_for_board')
    monkeypatch.setattr(p,'_semantic_search_guidance',lambda *a:dict(goal=np.array([0.,0.,-1.]),role='semantic_support_advance_heading'))
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:np.zeros(2))
    return p,np.zeros(3),SimpleNamespace(time_s=1.,sequence=10)


def test_initial_command_requires_the_full_remaining_turn(monkeypatch):
    p,pose,frame=setup_heading(monkeypatch);queries=[]
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:queries.append(t) or t<=.4)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    assert not p._travel(frame,pose,True).any() and queries==[4.]
    p._record_semantic_heading_certificate(frame,np.zeros(2))
    assert 'heading_initial_full_turn' not in p.semantic_search_state


def test_started_turn_rechecks_current_prefix_and_keeps_original_budget(monkeypatch):
    p,pose,frame=setup_heading(monkeypatch);queries=[]
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:queries.append(t) or True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    command=p._travel(frame,pose,True);p._record_semantic_heading_certificate(frame,command)
    initial=p.semantic_search_state['heading_initial_full_turn'].copy()
    assert queries==[4.] and initial['motion_authority'] is False
    p.grid.revision+=1
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:queries.append(t) or t<=.4)
    frame=SimpleNamespace(time_s=2.,sequence=20)
    command=p._travel(frame,pose,True);p._record_semantic_heading_certificate(frame,command)
    assert command[0]==0 and command[1]<0 and queries==[4.,.4]
    state=p.semantic_search_state
    assert state['heading_initial_full_turn']==initial and state['started']==1.
    assert state['goal']==[.5,0.,-1.] and state['heading_current_check']['source_sequence']==20
    assert not state['heading_current_check']['full_remaining_turn']
    assert p.target.fix is None and not p.target.complete_anchor


def test_rejected_current_frame_or_final_lease_cannot_record_initial_proof(monkeypatch):
    for status in ['nav3d_brake_before_current_frame_localization_gap','nav3d_native_lease_not_certified']:
        p,pose,frame=setup_heading(monkeypatch)
        monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
        monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
        command=p._travel(frame,pose,True);p.status=status
        p._record_semantic_heading_certificate(frame,np.zeros(2))
        assert 'heading_initial_full_turn' not in p.semantic_search_state


def test_initial_proof_cannot_bypass_current_geometry_or_native_brakes(monkeypatch):
    for reject in ['geometry','native']:
        p,pose,frame=setup_heading(monkeypatch)
        p.semantic_search_state['heading_initial_full_turn']=dict(source_sequence=0,motion_authority=False)
        monkeypatch.setattr(p.checker,'motion',lambda *a,**k:reject!='geometry')
        monkeypatch.setattr(p,'_gate',lambda *a,**k:reject!='native')
        assert not p._travel(frame,pose,True).any()


def test_unselected_branch_preserves_full_remaining_turn_recheck(monkeypatch):
    p,pose,frame=setup_heading(monkeypatch);p.settings['semantic_search']['certified_heading_prefix_after_initial_turn']=False
    p.semantic_search_state['heading_initial_full_turn']=dict(source_sequence=0,motion_authority=False)
    queries=[]
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:queries.append(t) or t<=.4)
    assert not p._travel(frame,pose,True).any() and queries==[4.]
