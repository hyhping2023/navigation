"""Known-component association and bounded recovery cannot create new targets."""
from copy import deepcopy
from types import SimpleNamespace
import json
import numpy as np
import pytest
from test_depth_v2_sink_parts import depth_tracker,part_masks
from test_depth_v2_sink_identity import frame,PROFILE
from test_depth_v2_staged_approach import policy_fixture
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.inference import FileSemanticDetector
from rgbdnav.contracts import transform,base_from_optical


def fixture():
    t,d=depth_tracker(part_count=20)
    t.config['development']['stage2_navigation']['target_identity']=load_nav3d(PROFILE)['development']['stage2_navigation']['target_identity']
    t.config['development']['stage2_navigation']['semantic_experiment']['sink_parts']['retain_known_faucet']=True
    for seq in range(3):t.update_native(frame(seq,seq*.5),np.zeros(3),[d])
    assert t.complete_anchor and t.fix['known_sink_pair_source']['sequence']==2
    support=dict(surface=np.array([1.4,0.,.76]),normal=np.array([-1.,0.]),sequence=19,time_s=1.9,
        geometry_kind='observed_outer_support')
    t.current_support=SimpleNamespace(planning_geometry=lambda f:support)
    t.identity_landmarks=(20,2.,[dict(mask=d['identity_part_mask'],score=.8,label='faucet')])
    return t,d,support


def test_current_faucet_requires_prior_real_pair_and_preserves_geometry():
    t,d,s=fixture();old=deepcopy(t.fix)
    t.update_native(frame(),np.zeros(3),[])
    assert t.fix['sequence']==20 and t.confirmed(2.)
    for k in ['center','surface','normal','finite_edge_tangent_interval_m','surface_source_height_range_m','geometry_source_sequence','geometry_source_time_s']:
        assert np.array_equal(t.fix[k],old[k])
    evidence=t.fix['identity_current_depth']
    assert evidence['support_source_sequence']==19 and evidence['prior_pair_source']['sequence']==2
    assert not evidence['geometry_refreshed'] and not evidence['free_space_authority']


@pytest.mark.parametrize('kind',['no_pair','unconfirmed','stale_support','future_support','no_support','not_outer',
    'stale_component','wrong_category','ambiguous','low_score','few_points','height','far','outside','in_front','wrong_label'])
def test_component_rejections(kind):
    t,d,s=fixture();landmarks=t.identity_landmarks[2]
    if kind=='no_pair':t.fix.pop('known_sink_pair_source')
    elif kind=='unconfirmed':t.complete_anchor=False
    elif kind=='stale_support':s['time_s']=1.
    elif kind=='future_support':s['time_s']=2.1
    elif kind=='no_support':t.current_support.planning_geometry=lambda f:None
    elif kind=='not_outer':s['geometry_kind']='retained_support_patch'
    elif kind=='stale_component':t.identity_landmarks=(19,1.9,landmarks)
    elif kind=='wrong_category':t.category='fridge'
    elif kind=='ambiguous':landmarks.append(deepcopy(landmarks[0]))
    elif kind=='low_score':landmarks[0]['score']=.44
    elif kind=='wrong_label':landmarks[0]['label']='container'
    else:
        _,cloud,_,_,_,uv,inside=t.adapter.project(None)
        cloud=cloud.copy();point=np.array([1.7,0.,1.06])
        if kind=='height':point[2]=.80
        elif kind=='far':point[0]=2.2
        elif kind=='outside':point[1]=.5
        elif kind=='in_front':point[0]=1.2
        if kind=='few_points':inside[-15:]=False
        cloud[-20:]=transform(np.repeat(point[None,:],20,axis=0),np.linalg.inv(base_from_optical(t.config['camera'])))
        t.adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,inside))
    old=deepcopy(t.fix);t.update_native(frame(),np.zeros(3),[])
    assert t.fix['sequence']==old['sequence'] and not t.association_diagnostics['accepted']


def test_landmark_transport_is_separate_and_resets_on_next_source(tmp_path):
    f,b=part_masks();shape=b['mask'].shape
    common=dict(masks=np.empty((0,*shape),bool),scores=[],surface_masks=np.empty((0,*shape),bool),surface_scores=[])
    np.savez(tmp_path/'000001.response.npz',**common,identity_landmark_masks=[f['mask']],identity_landmark_scores=[.8])
    np.savez(tmp_path/'000002.response.npz',**common)
    detector=FileSemanticDetector(tmp_path)
    for seq in [1,2]:
        result=detector.detect(SimpleNamespace(sequence=seq,time_s=seq*.1,rgb=np.zeros((*shape,3),np.uint8)),'sink')
        assert result==[] and detector.last_surfaces==[]
        assert len(detector.last_identity_landmarks)==(1 if seq==1 else 0)


def scan_fixture():
    s,p,pose=policy_fixture();p.category='sink';p.stage=3
    s.settings['rescan_stale_identity_categories']=['sink'];p.target.confirmed=lambda now:False
    p.target.current_support.planning_geometry=lambda fix:dict(sequence=20,observation_age_s=0.)
    p.docking_candidates.assess=lambda *a:(dict(status='certified_endpoint'),np.array([1.,0.,0.]))
    s.entered=2.;s.epoch=p.grid.geometry_epoch;s.hold=[(20,2.),(22,2.2),(24,2.4)]
    return s,p,pose


def test_stale_identity_with_free_endpoint_performs_gated_bounded_scan():
    s,p,pose=scan_fixture();calls=[];p._gate=lambda q,u:calls.append(u.copy()) or True;s.scan_index=1
    u=s.align(p,frame(30,3.),pose,True)
    assert p.status=='depth_v2_precision_reobserve_target' and u[0]==0 and 0<u[1]<=.2 and len(calls)==1
    p._gate=lambda *a:False
    assert not s.align(p,frame(31,3.1),pose,True).any()


def test_stopped_scan_requests_new_observation_and_current_identity_returns_to_precision(monkeypatch):
    s,p,pose=scan_fixture();s.scan_index=0
    s.align(p,frame(30,3.),pose,True);s.align(p,frame(35,3.5),pose,True)
    assert s.scan_index==1 and p.last_detection_s==-np.inf
    from femto_dev.close_approach import CloseApproachPolicy
    called=[];monkeypatch.setattr(CloseApproachPolicy,'_align',lambda *a:called.append(True) or np.zeros(2))
    p.target.confirmed=lambda now:True
    s.align(p,frame(36,3.6),pose,True)
    assert called==[True]


def test_model_retains_faucet_without_returning_a_sink_or_extra_queries():
    from contextlib import nullcontext
    from femto_dev.semantics import StationSAM
    f,b=part_masks();calls=[]
    def prompt(state,prompt):
        calls.append(prompt);return [f] if prompt=='faucet' else []
    fake=SimpleNamespace(processor=SimpleNamespace(set_image=lambda im:{},set_text_prompt=prompt),
        _decode=lambda out,shape:out,torch=SimpleNamespace(inference_mode=nullcontext,autocast=lambda *a,**k:nullcontext(),bfloat16=None))
    sam=StationSAM.__new__(StationSAM);sam.model=fake;sam.config=load_nav3d(PROFILE)
    detections,surfaces=sam.detect_scene(SimpleNamespace(rgb=np.zeros((120,160,3),np.uint8)),'sink')
    assert detections==[] and surfaces==[] and len(sam.last_identity_landmarks)==1
    assert calls.count('faucet')==1 and calls.count('black container')==1
    sam.detect_scene(SimpleNamespace(rgb=np.zeros((120,160,3),np.uint8)),'fridge')
    assert sam.last_identity_landmarks==[]
