"""Current observations remain available when primary masks cannot support 3-D."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
from contextlib import nullcontext
import numpy as np
import pytest
from femto_dev.semantics import StationSAM
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.staged_approach import configure
from test_depth_v2_sink_parts import part_masks
from test_depth_v2_sink_landmark import fixture
from test_depth_v2_sink_identity import frame

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v9.json'

def model_fixture(paired=True):
    faucet,basin=part_masks();primary=dict(mask=np.zeros_like(basin['mask']),score=.95)
    primary['mask'][45:50,70:80]=True
    calls=[];images=[]
    def prompt(state,prompt):
        calls.append(prompt)
        if prompt=='faucet':return [faucet]
        if prompt=='black container':return [basin] if paired else []
        return [primary] if prompt in ('sink','washbasin','kitchen sink') else []
    model=SimpleNamespace(processor=SimpleNamespace(set_image=lambda image:images.append(image) or {},set_text_prompt=prompt),
        _decode=lambda result,shape:result,
        torch=SimpleNamespace(inference_mode=nullcontext,autocast=lambda *a,**k:nullcontext(),bfloat16=None))
    sam=StationSAM.__new__(StationSAM);sam.model=model;sam.config=load_nav3d(PROFILE)
    return sam,faucet,basin,primary,calls,images

def test_primary_local_patch_does_not_suppress_a_current_depth_verifiable_pair():
    sam,f,b,primary,calls,images=model_fixture()
    result,_=sam.detect_scene(SimpleNamespace(rgb=np.zeros((120,160,3),np.uint8)),'sink')
    assert len(images)==1 and calls.count('faucet')==calls.count('black container')==1
    assert len(result)==1 and np.array_equal(result[0]['mask'],b['mask'])
    assert result[0]['identity_evidence']['depth_verification_required']
    assert np.array_equal(result[0]['identity_part_mask'],f['mask'])
    assert len(sam.last_identity_landmarks)==1

def test_no_pair_keeps_the_original_primary_and_separate_current_component():
    sam,f,b,primary,calls,images=model_fixture(paired=False)
    result,_=sam.detect_scene(SimpleNamespace(rgb=np.zeros((120,160,3),np.uint8)),'sink')
    assert len(result)==1 and np.array_equal(result[0]['mask'],primary['mask'])
    assert 'identity_evidence' not in result[0] and len(sam.last_identity_landmarks)==1
    assert len(images)==1

def retained_fixture(age=1.):
    t,d,s=fixture();options=load_nav3d(PROFILE)['development']['stage2_navigation']
    t.config['development']['stage2_navigation']['depth_v2']=options['depth_v2']
    s.update(time_s=2.-age,retained_measured_geometry=True,consistent_observations=3)
    t.current_support.association_geometry=lambda fix:s
    return t,d,s

@pytest.mark.parametrize('age',[.7,5.,15.])
def test_current_component_refreshes_identity_against_valid_retained_geometry_only(age):
    t,d,s=retained_fixture(age);old=deepcopy(t.fix)
    t.update_native(frame(),np.zeros(3),[])
    assert t.fix['sequence']==20 and t.confirmed(2.)
    e=t.fix['identity_current_depth']
    assert e['qualified_retained_support'] and e['support_observation_age_s']==age
    assert e['support_source_time_s']==2.-age and e['support_consistent_observations']==3
    assert not e['geometry_refreshed'] and not e['free_space_authority']
    for key in ['center','surface','normal','geometry_source_sequence','geometry_source_time_s']:
        assert np.array_equal(t.fix[key],old[key])
    assert s['time_s']==2.-age

@pytest.mark.parametrize('kind',['expired','future','not_qualified','not_retained','no_geometry','no_prior_pair','old_component'])
def test_retained_association_cannot_invent_renew_or_bypass_its_sources(kind):
    t,d,s=retained_fixture()
    if kind=='expired':s['time_s']=-13.01
    elif kind=='future':s['time_s']=2.01
    elif kind=='not_qualified':s['consistent_observations']=2
    elif kind=='not_retained':s['retained_measured_geometry']=False
    elif kind=='no_geometry':t.current_support.association_geometry=lambda fix:None
    elif kind=='no_prior_pair':t.fix.pop('known_sink_pair_source')
    elif kind=='old_component':t.identity_landmarks=(19,1.9,t.identity_landmarks[2])
    old=deepcopy(t.fix);t.update_native(frame(),np.zeros(3),[])
    assert t.fix['sequence']==old['sequence'] and t.fix['time_s']==old['time_s']
    assert not t.association_diagnostics['accepted']

@pytest.mark.parametrize('key,value',[('maximum_source_age_s',60.),('minimum_support_observations',1),
    ('refreshes_geometry',True),('motion_authority',True)])
def test_identity_reference_cannot_expand_geometry_or_motion_authority(key,value):
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['identity_with_retained_outer'][key]=value
    with pytest.raises(ValueError):configure(c)

def test_exact_original_two_case_sync_scope_is_kept():
    from test_depth_v2_sync_functional_gate import runner
    c=runner.read(PROFILE);a=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,list(runner.SYNC_SINK_CASES),120,c,False,a)
    with pytest.raises(ValueError):runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,['door_cold_start_09'],120,c,False,a)
