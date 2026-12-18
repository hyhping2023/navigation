"""Outlier continuity, measured close extent and certified precision behavior."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_support_geometry import CurrentSupportGeometry
from femto_dev.stage2_target_extent import CurrentTargetExtent
from rgbdnav.contracts import base_from_optical,transform,pose_matrix
from rgbdnav.planning import advance,wrap
from rgbd_v2.staged_approach import configure
from rgbd_v2.policy import DepthV2Policy

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v5.json'
def config():return load_nav3d(PROFILE)
def graph():return SimpleNamespace(anchor_id=0,source_pose=lambda a,p:np.asarray(p))
def fix():
    return dict(center=np.array([1.6,0.,.7]),surface=np.array([1.5,0.,.7]),normal=np.array([-1.,0.]),
        finite_edge_tangent_interval_m=[-.3,.3],surface_source_height_range_m=[.66,.74],
        finite_surface_validated=True,sequence=0,time_s=0.)
def measured(x):
    return dict(surface=np.array([x,0.,.72]),normal=np.array([-1.,0.]),quality=.9,
        geometry_kind='observed_outer_support',visible_patch_overlap_m=.5,measured_points=100)
def outer_fixture(monkeypatch):
    c=config();adapter=SimpleNamespace(project=lambda f:(None,np.zeros((0,3)),None,None,None,None,None))
    o=CurrentSupportGeometry(c,adapter,graph());candidate=[measured(1.3)]
    monkeypatch.setattr('rgbd_v2.staged_approach.outer_support_patch',lambda *a:deepcopy(candidate[0]))
    o.source=dict(measured(1.3),anchor_id=0,source_pose=np.zeros(3),time_s=10.,sequence=100,
        pose_budget=.01,consistent_observations=18)
    return o,candidate

def update(o,seq,time):
    return o.update(SimpleNamespace(sequence=seq,time_s=time),np.array([.7,0.,0.]),fix(),'sink',True,.01)

def test_one_inconsistent_frame_preserves_qualified_outer_reference_and_original_age(monkeypatch):
    o,c=outer_fixture(monkeypatch);c[0]=measured(1.33)
    assert not update(o,102,10.2)
    assert o.source['sequence']==100 and o.source['consistent_observations']==18
    o.now=11.;r=o.planning_geometry(fix())
    assert r['sequence']==100 and r['time_s']==10. and r['surface'][0]==pytest.approx(1.3)
    c[0]=measured(1.301);assert update(o,104,10.4)
    assert o.source['consistent_observations']==19 and o.source['sequence']==104
    assert o.pending_source is None

def test_three_independent_consistent_replacements_can_promote_new_outer(monkeypatch):
    o,c=outer_fixture(monkeypatch);c[0]=measured(1.33)
    assert not update(o,102,10.2)
    assert not update(o,104,10.4)
    assert update(o,106,10.6)
    assert o.source['sequence']==106 and o.source['consistent_observations']==3

def test_pending_outlier_cannot_extend_original_age_or_pose_budget(monkeypatch):
    o,c=outer_fixture(monkeypatch);c[0]=measured(1.33);update(o,102,10.2)
    o.now=25.01;assert o.planning_geometry(fix()) is None
    o.now=10.4;o.budget=.036;assert o.planning_geometry(fix()) is None
    assert o.source['time_s']==10.

def test_large_inward_shift_remains_rejected_without_pending_promotion(monkeypatch):
    o,c=outer_fixture(monkeypatch);c[0]=measured(1.36)
    for seq in (102,104,106):assert not update(o,seq,seq*.1)
    assert o.source['sequence']==100 and o.pending_source is None

def extent_fixture():
    c=config();pose=np.array([.7,0.,0.]);vv,uu=np.meshgrid(np.arange(1,31),np.arange(1,31),indexing='ij')
    uv=np.column_stack((uu.ravel(),vv.ravel()))
    y,z=np.meshgrid(np.linspace(-.24,.56,30),np.linspace(.68,.72,30))
    world=np.column_stack((np.full(y.size,1.6),y.ravel(),z.ravel()))
    cloud=transform(world,np.linalg.inv(pose_matrix(pose)@base_from_optical(c['camera'])))
    adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,np.ones(len(uv),bool)))
    e=CurrentTargetExtent(c,adapter,graph());mask=np.zeros((32,32),bool);mask[1:31,1:31]=True
    return e,pose,dict(mask=mask,score=.9),world,uv

def observe(e,pose,d,seq,time=None,**kw):
    time=seq*.1 if time is None else time;f=fix();f.update(sequence=seq,time_s=time)
    support=dict(measured(1.3),sequence=seq-1,time_s=time-.1)
    args=dict(category='sink',complete=True,detections=[d],support=support,pose_budget=.01);args.update(kw)
    return e.observe(SimpleNamespace(sequence=seq,time_s=time,rgb=np.zeros((32,32,3))),pose,f,**args)

def confirmed_extent():
    e,pose,d,world,uv=extent_fixture()
    assert not observe(e,pose,d,20)
    assert not observe(e,pose,d,22)
    assert observe(e,pose,d,24)
    return e,pose,d

def test_close_view_extent_requires_three_sources_and_clamps_total_correction():
    e,pose,d=confirmed_extent();r=e.planning_center(fix(),2.5,.01,np.array([-1.,0.]))
    assert r['center'][1]==pytest.approx(.1)
    assert abs(r['tangent_correction_m'])<=.1
    assert [s['sequence'] for s in r['confirmation_sources']]==[20,22,24]
    assert not r['free_space_authority'] and not r['semantic_confirmation_refreshed']
    for seq in (26,28,30):observe(e,pose,d,seq)
    assert e.planning_center(fix(),3.,.01,np.array([-1.,0.]))['center'][1]==pytest.approx(.1)

@pytest.mark.parametrize('kind',['cropped','ambiguous','no_target','unconfirmed','no_support','stale_support',
    'oblique','low_score','wrong_height','partial_extent','wrong_category','old_semantic'])
def test_invalid_close_view_cannot_replace_center(kind):
    e,pose,d,world,uv=extent_fixture();kw={}
    if kind=='cropped':d['mask'][:,0]=True
    elif kind=='ambiguous':kw['detections']=[d,deepcopy(d)]
    elif kind=='no_target':kw['detections']=[]
    elif kind=='unconfirmed':kw['complete']=False
    elif kind=='no_support':kw['support']=None
    elif kind=='stale_support':kw['support']=dict(measured(1.3),sequence=10,time_s=1.)
    elif kind=='oblique':pose=pose.copy();pose[2]=.3
    elif kind=='low_score':d['score']=.44
    elif kind in ('wrong_height','partial_extent'):
        if kind=='wrong_height':world[:,2]=1.2
        else:world[:,1]*=.3
        cloud=transform(world,np.linalg.inv(pose_matrix(pose)@base_from_optical(e.config['camera'])))
        e.adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,np.ones(len(uv),bool)))
    elif kind=='wrong_category':kw['category']='fridge'
    elif kind=='old_semantic':
        f=fix();f.update(sequence=19,time_s=1.9)
        assert not e.observe(SimpleNamespace(sequence=20,time_s=2.,rgb=np.zeros((32,32,3))),pose,f,'sink',True,[d],dict(measured(1.3),sequence=19,time_s=1.9),.01)
        return
    for seq in (20,22,24):assert not observe(e,pose,d,seq,**kw)
    assert e.source is None

def test_repeated_sources_and_short_span_cannot_establish_extent():
    e,pose,d,_,_=extent_fixture()
    for _ in range(4):assert not observe(e,pose,d,20)
    for seq,time in [(21,2.1),(22,2.2)]:assert not observe(e,pose,d,seq,time)
    assert e.source is None

def test_extent_age_budget_and_identity_are_not_renewed_by_partial_view():
    e,pose,d=confirmed_extent();d['mask'][:,0]=True
    for seq in (30,40,50):assert not observe(e,pose,d,seq)
    assert e.source['sequence']==24 and e.source['time_s']==pytest.approx(2.4)
    assert e.planning_center(fix(),17.41,.01,np.array([-1.,0.])) is None
    assert e.planning_center(fix(),3.,.036,np.array([-1.,0.])) is None
    changed=fix();changed['center'][1]=1.
    assert e.planning_center(changed,3.,.01,np.array([-1.,0.])) is None

def test_extent_and_semantic_center_keep_independent_graph_anchors():
    e,pose,d=confirmed_extent();delta=np.array([.03,-.02,.04])
    from femto_dev.stage2_slam import compose,move_points
    e.slam.source_pose=lambda a,p:compose(delta,p)
    c,s=np.cos(delta[2]),np.sin(delta[2]);rotation=np.array([[c,-s],[s,c]])
    f=fix();f['center']=move_points(f['center'][None,:],delta)[0]
    normal=rotation@np.array([-1.,0.]);expected=f['center'].copy();expected[:2]+=rotation@np.array([0.,.1])
    result=e.planning_center(f,3.,.01,normal)
    assert np.allclose(result['center'],expected)
    assert result['sequence']==24 and f['time_s']==0.

def precision_fixture():
    p=SimpleNamespace(sink_precision=config()['development']['stage2_navigation']['depth_v2']['staged_approach']['close_precision'],category='sink',
        close=dict(longitudinal_tolerance_m=.025,lateral_tolerance_m=.025,yaw_tolerance_rad=.006,
            heading_deadband_rad=.004,heading_rate_limit_rad_s=.2,precision_speed_m_s=.03))
    calls=[]
    def gate(q,g,v,w):calls.append((v,w));return np.array([v,w])
    p._gate_actions=gate
    return p,calls

def test_precision_corrects_lateral_error_with_original_speed_limits_and_gates():
    p,calls=precision_fixture();pose=np.zeros(3);goal=np.array([.3,.1,0.])
    for _ in range(700):
        command=DepthV2Policy._precision(p,pose,goal)
        assert 0<=command[0]<=.03 and abs(command[1])<=.2
        pose=advance(pose,command,.1)
        if abs(pose[0]-.3)<=.025 and abs(pose[1]-.1)<=.025 and abs(wrap(pose[2]))<=.006:break
    assert abs(pose[0]-.3)<=.025 and abs(pose[1]-.1)<=.025 and abs(wrap(pose[2]))<=.006
    assert len(calls)>10

def test_precision_does_not_bypass_failed_sweep():
    p,_=precision_fixture();p._gate_actions=lambda *args:None
    assert DepthV2Policy._precision(p,np.zeros(3),np.array([.3,.1,0.])) is None

@pytest.mark.parametrize('path,key,value',[('stable_outer_reference','minimum_observations',1),
    ('close_precision','maximum_heading_offset_rad',1.),('close_view_extent','writes_free_map',True),
    ('close_view_extent','maximum_age_s',30.),('close_view_extent','refreshes_semantic_identity',True)])
def test_configuration_keeps_original_evidence_and_motion_boundaries(path,key,value):
    c=config();s=c['development']['stage2_navigation']
    section=s['target_geometry'] if path=='close_view_extent' else s['depth_v2']['staged_approach']
    section[path][key]=value
    with pytest.raises(ValueError):configure(c)

def test_new_revision_uses_original_two_case_scope():
    from test_depth_v2_sync_functional_gate import runner
    c=runner.read(PROFILE);a=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,list(runner.SYNC_SINK_CASES),120,c,False,a)
    with pytest.raises(ValueError):runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,['door_cold_start_09'],120,c,False,a)

def test_measured_extent_packet_is_json_serializable():
    import json
    e,pose,d=confirmed_extent()
    observer=CurrentSupportGeometry(e.config,e.adapter,e.slam);observer.extent=e
    observer.source=dict(measured(1.3),anchor_id=0,source_pose=pose,time_s=2.4,sequence=24,
        pose_budget=.01,consistent_observations=3)
    observer.now=2.5;observer.budget=.01
    result=observer.planning_geometry(fix())
    packet={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in result.items()}
    assert json.loads(json.dumps(packet))['target_extent']['center'][1]==pytest.approx(.1)
