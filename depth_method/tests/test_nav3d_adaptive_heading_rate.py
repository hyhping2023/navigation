"""Reduce rate inside current view support; retain every motion interlock."""
from types import SimpleNamespace
import numpy as np
from test_nav3d_heading_execution_prefix import setup_heading


def adaptive(monkeypatch):
    p,pose,frame=setup_heading(monkeypatch)
    p.settings['semantic_search'].update(adaptive_heading_prefix_rate=True,
        heading_prefix_rates_rad_s=[.25,.12,.06])
    p.semantic_search_state['heading_initial_full_turn']=dict(source_sequence=0,motion_authority=False)
    return p,pose,frame


def test_strongest_supported_rate_passes_current_geometry_and_native_brakes(monkeypatch):
    p,pose,frame=adaptive(monkeypatch);checked=[];gated=[]
    model=SimpleNamespace(available=True,settings=dict(minimum_support=.6),
        path_support=lambda q,m:1. if abs(m[0][0][1])<=.12 else .02)
    monkeypatch.setattr(p,'_localization_view_model',lambda:model)
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:checked.append((c.copy(),t)) or True)
    monkeypatch.setattr(p,'_gate',lambda q,c:gated.append(c.copy()) or True)
    command=p._travel(frame,pose,True)
    assert np.array_equal(command,[0.,-.12]) and checked[0][1]==.4
    assert len(checked)==len(gated)==1 and np.array_equal(gated[0],command)
    assert p.semantic_search_state['started']==1. and p.target.fix is None


def test_all_unsupported_rates_stop_without_lowering_support_threshold(monkeypatch):
    p,pose,frame=adaptive(monkeypatch)
    model=SimpleNamespace(available=True,settings=dict(minimum_support=.6),path_support=lambda *a:.59)
    monkeypatch.setattr(p,'_localization_view_model',lambda:model)
    monkeypatch.setattr(p.checker,'motion',lambda *a:(_ for _ in ()).throw(AssertionError('Unsupported view cannot enter geometry')))
    assert not p._travel(frame,pose,True).any() and model.settings['minimum_support']==.6


def test_lower_rate_still_requires_all_native_brakes(monkeypatch):
    p,pose,frame=adaptive(monkeypatch)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:False)
    assert not p._travel(frame,pose,True).any()


def test_initial_turn_keeps_full_sweep_before_rate_adaptation(monkeypatch):
    p,pose,frame=adaptive(monkeypatch);del p.semantic_search_state['heading_initial_full_turn'];queries=[]
    monkeypatch.setattr(p.checker,'motion',lambda q,c,t:queries.append((float(c[1]),t)) or False)
    assert not p._travel(frame,pose,True).any() and queries==[(-.25,4.)]


def test_unselected_adaptation_preserves_original_rate_rejection(monkeypatch):
    p,pose,frame=adaptive(monkeypatch);p.settings['semantic_search']['adaptive_heading_prefix_rate']=False
    model=SimpleNamespace(available=True,settings=dict(minimum_support=.6),
        path_support=lambda q,m:float(abs(m[0][0][1])<=.12))
    monkeypatch.setattr(p,'_localization_view_model',lambda:model)
    assert not p._travel(frame,pose,True).any()
