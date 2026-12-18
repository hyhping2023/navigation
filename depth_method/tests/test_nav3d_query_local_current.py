from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import importlib.util,sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
from femto_dev.stage2_evidence import PersistentEvidenceMap as Eager
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_body import LayeredBodyChecker
from femto_dev import stage2_evidence as fast
from femto_dev import stage2_views3d as views

def config():
 c=load_nav3d(ROOT/'depth_method/config/femto_stage2_nav3d_r50.json');c['mapping']['extent_m']=4.;return c

def pair():
 old=config();new=deepcopy(old);new['development']['stage2_navigation']['evidence']['query_local_current_frame_free']=True
 return Eager(old),fast.PersistentEvidenceMap(new)

def integrate(g,depth,time_s,sequence):return g.integrate(SimpleNamespace(depth_m=depth,time_s=time_s,sequence=sequence),np.zeros(3))

def test_current_hits_and_four_full_depth_clears_match_eager_frame_by_frame():
 a,b=pair();near=np.full((512,512),1.,np.float32);far=np.full_like(near,2.5)
 for i,depth in enumerate([near,far,far,far,far]):
  for g in [a,b]:integrate(g,depth,i*.2,i)
  assert np.array_equal(a.occupied,b.occupied)
 assert (b.clear_count>=4).any()
 assert b.lazy_history_active and len(b.sources)==5 and not b.sources[-1].depth.flags.writeable

def test_invalid_frame_resets_obstacle_clearing_identically():
 a,b=pair();near=np.full((512,512),1.,np.float32);far=np.full_like(near,2.5);bad=np.full_like(near,np.nan)
 for i,depth in enumerate([near,far,far,bad,far,far,far]):
  for g in [a,b]:integrate(g,depth,i*.2,i)
  assert np.array_equal(a.occupied,b.occupied)

def test_current_free_proof_is_still_qualified_by_original_depth():
 a,b=pair();far=np.full((512,512),2.5,np.float32)
 for g in [a,b]:
  integrate(g,far,0.,0);integrate(g,far,.2,2);g.current_pose=np.zeros(3)
 poses=[np.array([.05,0.,0.]),np.array([.2,0.,.1]),np.array([.5,0.,0.])]
 for q in poses:
  ra=LayeredBodyChecker(a).assess(q);rb=LayeredBodyChecker(b).assess(q)
  assert (ra['valid'],ra['reason'])==(rb['valid'],rb['reason'])
 assert np.isclose(a.pose_budget,b.pose_budget)

def test_invalid_depth_never_materializes_free_and_no_source_is_fabricated():
 c=config();c['development']['stage2_navigation']['evidence']['query_local_current_frame_free']=True
 g=fast.PersistentEvidenceMap(c);bad=np.full((512,512),np.nan,np.float32)
 integrate(g,bad,0.,0);integrate(g,bad,.2,2)
 assert not np.isfinite(g.free_at).any() and not g.occupied.any() and len(g.archive)==2
 assert not LayeredBodyChecker(g).assess(np.array([.2,0.,0.]))['valid']

def test_local_current_fusion_cannot_be_enabled_without_local_proof_queries():
 c=config();c['development']['stage2_navigation']['evidence'].update(query_local_current_frame_free=True,local_history_queries=False)
 with pytest.raises(ValueError):fast.PersistentEvidenceMap(c)

def view_fixture(monkeypatch):
 c=config();p=c['development']['stage2_navigation']['views'];p.update(budget_hypothesis_generation=True,maximum_scored_hypotheses=3,generation_budget_fraction=.4,soft_search_budget_s=100.,measured_return_support=False,context_gain_weight=0.,maximum_path_checks=4)
 g=Eager(c);g.time=0.;g.free_at[:]=0.;g.revision+=1;g.current_pose=np.zeros(3)
 checker=LayeredBodyChecker(g);monkeypatch.setattr(checker,'motion',lambda *a,**k:False)
 monkeypatch.setattr(views,'potential_volume_visibility',lambda g,q,points:np.ones(len(points),bool))
 return views.ObservationPlanner(c),checker,g

def test_hypothesis_cap_bounds_scoring_and_resumes_another_part_of_catalogue(monkeypatch):
 p,checker,g=view_fixture(monkeypatch);before=g.free_at.copy();probe=np.array([[1.,0.,.8]])
 assert p.select(checker,np.zeros(3),probe,[],lambda *a:False,allow_diagnostic=False) is None
 a=p.last_search.copy();assert a['scored_hypotheses']==3 and a['generation_truncated']
 p.select(checker,np.zeros(3),probe,[],lambda *a:False,allow_diagnostic=False)
 assert p.last_search['hypothesis_cursor']!=a['hypothesis_cursor'] and np.array_equal(g.free_at,before)

def test_generation_budget_includes_expensive_visibility_scoring(monkeypatch):
 p,checker,g=view_fixture(monkeypatch);p.settings['soft_search_budget_s']=1.;p.settings['maximum_scored_hypotheses']=64
 clock=SimpleNamespace(value=0.)
 monkeypatch.setattr(views,'time',SimpleNamespace(monotonic=lambda:clock.value))
 def visibility(g,q,points):clock.value+=.3;return np.ones(len(points),bool)
 monkeypatch.setattr(views,'potential_volume_visibility',visibility)
 p.select(checker,np.zeros(3),np.array([[1.,0.,.8]]),[],lambda *a:False,allow_diagnostic=False)
 assert p.last_search['generation_truncated'] and p.last_search['scored_hypotheses']==1
 assert p.last_search['generation_elapsed_wall_s']<=.61
