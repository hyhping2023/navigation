"""Current semantic depth can retain an identity without inventing a plane."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_docking3d import AnchoredSurfaceTracker
from rgbdnav.contracts import base_from_optical,transform
from rgbd_v2.staged_approach import configure
from test_depth_v2_staged_recovery import tracker_fixture

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v4.json'
def fixture(anchored=False,enabled=True):
    t,d=tracker_fixture('none','sink',True)
    t.config['development']['stage2_navigation']['target_identity']=load_nav3d(PROFILE)['development']['stage2_navigation']['target_identity']
    if not enabled:t.config['development']['stage2_navigation']['target_identity'].pop('current_depth_reconfirmation')
    _,cloud,_,_,_,uv,inside=t.adapter.project(None);uv=uv.copy();uv[:,1]+=2
    adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,inside))
    d['mask']=np.roll(d['mask'],2,axis=0);d['surfaces']=[dict(mask=d['mask'],score=.9)];t.adapter=adapter
    if anchored:t=AnchoredSurfaceTracker(t.config,'sink',adapter,SimpleNamespace(anchor_id=0,source_pose=lambda a,p:p))
    for seq in range(3):t.update_native(frame(seq,seq*.5),np.zeros(3),[d])
    assert t.complete_anchor
    return t,d,uv

def frame(seq=20,time=2.):return SimpleNamespace(sequence=seq,time_s=time,rgb=np.zeros((32,32,3)))

def close_view(t,d,uv,dx=.45,dy=0.,z=.76,count=None):
    y=np.linspace(-.19,.19,len(uv));points=np.column_stack((np.full(len(y),1.5+dx),y+dy,np.full(len(y),z)))
    if count is not None:points=points[:count];uv=uv[:count]
    cloud=transform(points,np.linalg.inv(base_from_optical(t.config['camera'])))
    t.adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,np.ones(len(cloud),bool)))
    d=deepcopy(d);d['surfaces']=[]
    return d

def test_shifted_visible_part_refreshes_current_identity_but_no_geometric_field():
    t,d,uv=fixture();old=deepcopy(t.fix);d=close_view(t,d,uv)
    t.update_native(frame(),np.zeros(3),[d])
    assert t.confirmed(2.) and t.fix['sequence']==20 and t.fix['time_s']==2.
    for k in ['center','surface','normal','finite_edge_tangent_interval_m','surface_source_height_range_m']:
        assert np.array_equal(t.fix[k],old[k])
    assert t.fix['geometry_source_sequence']==old['geometry_source_sequence']
    assert t.fix['geometry_source_time_s']==old['geometry_source_time_s']
    assert t.fix['geometry_reused'] and t.fix['identity_only_current_depth']
    evidence=t.fix['identity_current_depth']
    assert evidence['visible_center'][0]>old['center'][0]+.4
    assert evidence['matched_fraction']==1. and not evidence['geometry_refreshed'] and not evidence['free_space_authority']
    assert t.association_diagnostics['geometric_surface_refreshed'] is False

@pytest.mark.parametrize('kind',['far','in_front','side','height','few_points','no_detection','low_score',
    'ambiguous','unconfirmed','expired','no_finite_surface','wrong_category','invalid_parts'])
def test_reconfirmation_cannot_establish_switch_or_invent_current_evidence(kind):
    t,d,uv=fixture();kw={}
    if kind=='far':kw['dx']=.65
    elif kind=='in_front':kw['dx']=-.12
    elif kind=='side':kw['dy']=.6
    elif kind=='height':kw['z']=1.
    elif kind=='few_points':kw['count']=19
    d=close_view(t,d,uv,**kw);ds=[d];time=2.
    if kind=='no_detection':ds=[]
    elif kind=='low_score':d['score']=.44
    elif kind=='ambiguous':ds=[d,deepcopy(d)]
    elif kind=='unconfirmed':t.complete_anchor=False
    elif kind=='expired':time=62.
    elif kind=='no_finite_surface':t.fix['finite_surface_validated']=False
    elif kind=='wrong_category':t.category='fridge'
    elif kind=='invalid_parts':d.update(identity_evidence={'method':'sink_faucet_basin_pair_v1'},identity_part_mask=np.zeros((2,2)))
    old=deepcopy(t.fix);t.update_native(frame(time=time),np.zeros(3),ds)
    assert t.fix['sequence']==old['sequence'] and t.fix['time_s']==old['time_s']
    assert not t.association_diagnostics['accepted']

def test_disabled_candidate_keeps_original_rejection():
    t,d,uv=fixture(enabled=False);d=close_view(t,d,uv)
    t.update_native(frame(),np.zeros(3),[d])
    assert t.fix['sequence']==2 and not t.association_diagnostics['accepted']

def test_anchored_reconfirmation_keeps_original_source_geometry_through_reanchor():
    t,d,uv=fixture(anchored=True);old=deepcopy(t.source_fix);d=close_view(t,d,uv)
    t.update_native(frame(),np.zeros(3),[d]);t.reanchor()
    assert t.fix['sequence']==20 and t.fix['geometry_source_sequence']==old['geometry_source_sequence']
    assert t.fix['identity_only_current_depth'] and t.fix['identity_current_depth']['semantic_source_sequence']==20
    assert np.array_equal(t.fix['center'],old['center']) and np.array_equal(t.fix['normal'],old['normal'])

def test_a_later_full_measurement_replaces_identity_only_provenance():
    t,d,uv=fixture(anchored=True);original_adapter=t.adapter;original_detection=deepcopy(d)
    d=close_view(t,d,uv);t.update_native(frame(),np.zeros(3),[d]);t.reanchor()
    assert t.fix['identity_only_current_depth']
    t.adapter=original_adapter;t.update_native(frame(21,2.5),np.zeros(3),[original_detection]);t.reanchor()
    assert not t.fix['identity_only_current_depth'] and t.fix['identity_current_depth'] is None
    assert t.fix['geometry_source_sequence']==21 and t.fix['geometry_source_time_s']==2.5

@pytest.mark.parametrize('field,value',[('categories',['sink','fridge']),('writes_free_map',True),('refreshes_surface_geometry',True)])
def test_configuration_cannot_turn_identity_into_geometry_authority(field,value):
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['target_identity']['current_depth_reconfirmation'][field]=value
    with pytest.raises(ValueError):configure(c)

def test_new_revision_uses_original_exact_two_case_sync_scope():
    from test_depth_v2_sync_functional_gate import runner
    c=runner.read(PROFILE);a=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,list(runner.SYNC_SINK_CASES),120,c,False,a)
    with pytest.raises(ValueError):runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,['door_cold_start_09'],120,c,False,a)
