"""A current object confirmation cannot poison qualified metric geometry."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_targets import FiniteSurfaceTracker
from test_depth_v2_sink_precision import extent_fixture,fix

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v13.json'


def setup(monkeypatch):
    c=load_nav3d(PROFILE);e,pose,detection,world,uv=extent_fixture()
    tracker=FiniteSurfaceTracker(c,'sink',e.adapter)
    tracker.fix=fix();tracker.fix.update(sequence=7,time_s=.7,geometry_source_sequence=7,geometry_source_time_s=.7)
    tracker.complete_anchor=True;tracker.precision_reference=SimpleNamespace(ever_qualified=True)
    frame=SimpleNamespace(sequence=20,time_s=2.,rgb=np.zeros((32,32,3)))
    detection=dict(detection,surfaces=[dict(mask=detection['mask'],score=.9)])
    def semantic_plane_must_not_run(*a,**k):raise RuntimeError('semantic plane fitter was invoked')
    monkeypatch.setattr('femto_dev.stage2_targets.vertical_plane',semantic_plane_must_not_run)
    return tracker,frame,pose,detection


def test_current_depth_refreshes_identity_but_retains_original_geometry_without_fitting_a_new_plane(monkeypatch):
    t,frame,pose,d=setup(monkeypatch);original=deepcopy(t.fix)
    t.update_native(frame,pose,[d])
    assert t.fix['sequence']==20 and t.fix['time_s']==2. and t.fix['geometry_reused']
    assert t.fix['geometry_source_sequence']==7 and t.fix['geometry_source_time_s']==.7
    for key in ['center','normal','surface']:assert np.array_equal(t.fix[key],original[key])
    assert t.fix['finite_edge_tangent_interval_m']==original['finite_edge_tangent_interval_m']
    r=t.association_diagnostics
    assert r['qualified_identity_priority'] and r['semantic_plane_fitting_skipped']
    assert r['identity_current_depth']['matched_fraction']>=.5
    assert not r['geometric_surface_refreshed'] and not r['free_space_authority']


@pytest.mark.parametrize('kind',['empty','ambiguous','low_score','bad_shape','stale_identity'])
def test_failed_current_association_neither_renews_identity_nor_accepts_a_new_semantic_plane(monkeypatch,kind):
    t,frame,pose,d=setup(monkeypatch);inputs=[d]
    if kind=='empty':inputs=[]
    elif kind=='ambiguous':inputs=[d,deepcopy(d)]
    elif kind=='low_score':d['score']=.1
    elif kind=='bad_shape':d['mask']=np.zeros((4,4),bool)
    elif kind=='stale_identity':frame.time_s=61.
    t.update_native(frame,pose,inputs)
    assert t.fix['sequence']==7 and t.fix['time_s']==.7
    assert t.association_diagnostics['reasons']['qualified_identity_not_associated']==1


@pytest.mark.parametrize('kind',['unqualified','no_reference','old_profile','other_category'])
def test_semantic_geometry_fitting_remains_available_before_qualification_and_for_other_profiles(monkeypatch,kind):
    t,frame,pose,d=setup(monkeypatch)
    if kind=='unqualified':t.precision_reference.ever_qualified=False
    elif kind=='no_reference':t.precision_reference=None
    elif kind=='old_profile':t.config['development']['stage2_navigation']['depth_v2']['staged_approach'].pop('qualified_identity_priority')
    elif kind=='other_category':t.category='fridge'
    with pytest.raises(RuntimeError,match='semantic plane fitter'):t.update_native(frame,pose,[d])


@pytest.mark.parametrize('key,value',[('refreshes_geometry',True),('writes_free_map',True),
    ('motion_authority',True),('require_qualified_reference',False),('categories',['fridge'])])
def test_priority_condition_cannot_expand_its_authority_or_scope(key,value):
    from rgbd_v2.staged_approach import configure
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['qualified_identity_priority'][key]=value
    with pytest.raises(ValueError):configure(c)
