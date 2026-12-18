"""A short support prefix must not starve a longer measured corridor."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d


def test_short_measured_support_is_retained_without_preempting_corridor_search(monkeypatch):
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_r54.json')
    c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2
    candidate=dict(id=0,inspections=0,center=np.array([1.6,0.,.8]),source_pose=[0.,0.,0.],
        anchor_id=0,time_s=1.,score=.9,cropped_left=False,cropped_right=False)
    monkeypatch.setattr(p.semantic_search_memory,'candidates',lambda *a:[(.9,candidate,candidate['center'])])
    monkeypatch.setattr(p,'_support_departure_length',lambda *a:.275)
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:np.array(q))
    frame=SimpleNamespace(time_s=1.,sequence=10)
    assert p._choose_support_task(frame,np.zeros(3)) is None
    assert not p.semantic_support_queries[0]['eligible']
    assert p.semantic_search_state is None


def test_long_measured_support_can_still_start_the_original_semantic_task(monkeypatch):
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_r54.json')
    c['mapping']['extent_m']=4.;p=Nav3DPolicy(c,'board');p.stage=2
    candidate=dict(id=0,inspections=0,center=np.array([1.6,0.,.8]),source_pose=[0.,0.,0.],
        anchor_id=0,time_s=1.,score=.9,cropped_left=False,cropped_right=False)
    monkeypatch.setattr(p.semantic_search_memory,'candidates',lambda *a:[(.9,candidate,candidate['center'])])
    monkeypatch.setattr(p,'_support_departure_length',lambda *a:.6)
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:np.array(q))
    assert p._choose_support_task(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3)) is not None
    assert p.semantic_support_queries[0]['eligible']
