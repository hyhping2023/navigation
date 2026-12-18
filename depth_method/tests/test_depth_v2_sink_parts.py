"""Composed sink identity needs both current masks and consistent depth."""
from copy import deepcopy
from types import SimpleNamespace
from contextlib import nullcontext
import numpy as np
import pytest
from femto_dev.semantics import compose_sink_parts,StationSAM
from test_depth_v2_staged_recovery import tracker_fixture
from rgbdnav.contracts import transform,base_from_optical
from femto_dev.inference import FileSemanticDetector
import json


def part_masks():
    basin=np.zeros((120,160),bool);basin[65:105,30:130]=True
    faucet=np.zeros_like(basin);faucet[20:60,90:96]=True
    return dict(mask=faucet,score=.8),dict(mask=basin,score=.7)


def test_pair_keeps_only_measured_basin_and_requires_both_parts():
    f,b=part_masks();r=compose_sink_parts([f],[b])
    assert len(r)==1 and r[0]['score']==.7
    assert np.array_equal(r[0]['mask'],b['mask'])
    assert np.array_equal(r[0]['identity_part_mask'],f['mask'])
    assert compose_sink_parts([],[b])==compose_sink_parts([f],[])==[]


@pytest.mark.parametrize('kind',['side','below','far_above','too_wide','ambiguous_basin','ambiguous_faucet','low_score'])
def test_wrong_or_ambiguous_part_pair_is_rejected(kind):
    f,b=part_masks();fs=[f];bs=[b]
    if kind=='side':f['mask']=np.roll(f['mask'],60,axis=1)
    if kind=='below':f['mask']=np.roll(f['mask'],60,axis=0)
    if kind=='far_above':f['mask'][:]=False;f['mask'][0:20,90:96]=True
    if kind=='too_wide':f['mask'][:]=False;f['mask'][20:60,30:130]=True
    if kind=='ambiguous_basin':bs.append(deepcopy(b))
    if kind=='ambiguous_faucet':fs.append(deepcopy(f))
    if kind=='low_score':f['score']=.44
    assert compose_sink_parts(fs,bs)==[]


def depth_tracker(horizontal=.2,height=.3,part_count=8,enabled=True):
    t,d=tracker_fixture('none','sink',True)
    # The original fixture has a top-clipped mask; shift all measured pixels
    # down so this test isolates composed identity from the crop rule.
    _,cloud,_,_,_,uv,inside=t.adapter.project(None)
    uv=uv.copy();uv[:,1]+=2;d['mask']=np.roll(d['mask'],2,axis=0);d['surfaces']=[dict(mask=d['mask'],score=.9)]
    point=np.array([1.5+horizontal,0.,.76+height])
    part_cloud=transform(np.repeat(point[None,:],part_count,axis=0),np.linalg.inv(base_from_optical(t.config['camera'])))
    part_uv=np.column_stack((np.arange(part_count)+2,np.full(part_count,31)))
    cloud=np.concatenate([cloud,part_cloud]);uv=np.concatenate([uv,part_uv])
    t.adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,np.ones(len(cloud),bool)))
    part=np.zeros((32,32),bool);part[31,2:2+part_count]=True
    d.update(identity_part_mask=part,identity_evidence={'method':'sink_faucet_basin_pair_v1'})
    t.config['development']['stage2_navigation']['semantic_experiment']['sink_parts']={'enabled':enabled}
    return t,d


@pytest.mark.parametrize('horizontal,height,count,enabled,accepted',[
    (.2,.3,8,True,True),(.7,.3,8,True,False),(.2,-.2,8,True,False),
    (.2,.8,8,True,False),(.2,.3,5,True,False),(.2,.3,8,False,False)])
def test_same_frame_depth_and_original_three_source_confirmation(horizontal,height,count,enabled,accepted):
    t,d=depth_tracker(horizontal,height,count,enabled)
    for i in range(3):
        t.update_native(SimpleNamespace(sequence=i,time_s=i*.5,rgb=np.zeros((32,32,3))),np.zeros(3),[d])
        if i<2:assert not t.complete_anchor
    assert t.complete_anchor==accepted
    if accepted:assert t.fix['finite_surface_validated'] and t.fix['identity_evidence']


def test_transport_keeps_part_mask_without_putting_it_in_support_pool(tmp_path):
    f,b=part_masks();d=compose_sink_parts([f],[b])[0]
    np.savez(tmp_path/'000001.response.npz',masks=[b['mask']],scores=[.7],
        surface_masks=[b['mask']],surface_scores=[.7],identity_part_masks=[f['mask']],
        identity_evidence_json=json.dumps([d['identity_evidence']]))
    frame=SimpleNamespace(sequence=1,time_s=.1,rgb=np.zeros((120,160,3),np.uint8))
    got=FileSemanticDetector(tmp_path).detect(frame,'sink')[0]
    assert np.array_equal(got['identity_part_mask'],f['mask'])
    assert len(got['surfaces'])==1 and np.array_equal(got['surfaces'][0]['mask'],b['mask'])


@pytest.mark.parametrize('category,primary,enabled,extra',[('sink',False,True,True),('sink',True,True,False),('sink',False,False,False),('fridge',False,True,False)])
def test_fallback_uses_same_image_only_when_sink_primary_empty(category,primary,enabled,extra):
    f,b=part_masks();calls=[];images=[]
    def prompt(state,prompt):
        calls.append(prompt)
        if prompt=='faucet':return [f]
        if prompt=='black container':return [b]
        return [b] if primary else []
    processor=SimpleNamespace(set_image=lambda im:images.append(im) or {},set_text_prompt=prompt)
    fake=SimpleNamespace(processor=processor,_decode=lambda out,shape:out,
        torch=SimpleNamespace(inference_mode=nullcontext,autocast=lambda *a,**k:nullcontext(),bfloat16=None))
    sam=StationSAM.__new__(StationSAM);sam.model=fake
    sam.config={'development':{'stage2_navigation':{'semantic_experiment':{'enabled':True,'sink_parts':{'enabled':enabled,'revision':'sink-faucet-basin-pair-v1'}}}}}
    detections,_=sam.detect_scene(SimpleNamespace(rgb=np.zeros((120,160,3),np.uint8)),category)
    assert len(images)==1 and ('faucet' in calls)==extra and ('black container' in calls)==extra
    if extra:assert detections[0]['identity_evidence']['depth_verification_required']


@pytest.mark.parametrize('name',[
    'test_external_worker_preserves_capture_timestamp_and_has_no_driver_interface',
    'test_control_process_ticks_and_expires_during_a_blocked_driver',
    'test_control_process_rejects_foreign_capture_clock_and_old_emergency_source'])
def test_only_exact_unused_readiness_failure_is_scoped(name):
    from test_depth_v2_sync_functional_gate import runner,suite
    xml=suite('assert 123.1 < 123.0','>               assert time.perf_counter()<deadline;time.sleep(.02)',name)
    for scope in ('all_checks',runner.SYNC_RECOVERY_SCOPE,runner.SYNC_RAY_SCOPE):
        assert not runner.engineering_gate(xml,1,scope)['functional_gate_passed']
    for prefix in ('','client.poll();','result=client.poll();'):
        xml=suite('assert 123.1 < 123.0','> '+prefix+'assert time.perf_counter()<deadline;time.sleep(.02)',name)
        gate=runner.engineering_gate(xml,1,runner.SYNC_SINK_SCOPE)
        assert gate['functional_gate_passed'] and gate['failed']==1 and not gate['real_time_accepted']
    wrong=suite('assert 123.1 < 123.0','assert time.perf_counter()<deadline\n> assert lease.is_valid()',name)
    assert not runner.engineering_gate(wrong,1,runner.SYNC_SINK_SCOPE)['functional_gate_passed']


def test_sink_scope_multiple_readiness_failures_do_not_forgive_map_failure():
    from test_depth_v2_sync_functional_gate import runner,suite
    import xml.etree.ElementTree as ET
    xml=suite('assert 123.1 < 123.0','> assert time.perf_counter()<deadline')
    group=xml.find('testsuite')
    for name in ('test_external_worker_preserves_capture_timestamp_and_has_no_driver_interface',
                 'test_control_process_rejects_foreign_capture_clock_and_old_emergency_source'):
        x=suite('assert 123.1 < 123.0','> result=client.poll();assert time.monotonic()<deadline',name)
        group.append(x.findall('.//testcase')[-1])
    assert runner.engineering_gate(xml,1,runner.SYNC_SINK_SCOPE)['functional_gate_passed']
    ET.SubElement(group.find('testcase'),'failure',message='route incomplete').text='assert route["complete"]'
    assert not runner.engineering_gate(xml,1,runner.SYNC_SINK_SCOPE)['functional_gate_passed']


def test_sink_scope_is_exactly_two_current_cases_without_live_control():
    from test_depth_v2_sync_functional_gate import runner
    c=runner.read(runner.ROOT/'depth_method/config/femto_depth_v2_staged_recovery_v2.json')
    a=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    k=dict(scope=runner.SYNC_SINK_SCOPE,names=list(runner.SYNC_SINK_CASES),duration=120.,settings=c,register_experiment=False,authorization=a)
    runner.validate_functional_scope(**k)
    for mutation in ('different_case','live_control','wrong_candidate','registration','extended_time'):
        v=deepcopy(k)
        if mutation=='different_case':v['names'][0]='door_cold_start_01'
        if mutation=='live_control':v['settings']['depth_v2']['system']={'enabled':True}
        if mutation=='wrong_candidate':v['settings']['revision']='rgbd-v2-staged-recovery-dev-v1'
        if mutation=='registration':v['register_experiment']=True
        if mutation=='extended_time':v['duration']=121.
        with pytest.raises(ValueError):runner.validate_functional_scope(**v)


def test_startup_deadline_keeps_first_zero_frame_but_rejects_started_motion(tmp_path):
    from audit_depth_v2_full_height import verify_startup_failure
    import hashlib
    f=tmp_path/'native/case';f.mkdir(parents=True)
    (f/'source_sha256.json').write_text('{}');(f/'failure.json').write_text('{"reason":"loading_deadline"}')
    rows=[dict(observation_sequence=0,observation_time_s=0.,stage=1,command_vw=[0.,0.],receiver_applied_vw=[0.,0.])]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    def write_receipt():
        (f/'decisions.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
        return dict(case='case',decision_frames=len(rows),strict=None,practical=None,complete_navigation=False,
            failure_sha256=sha(f/'failure.json'),decisions_sha256=sha(f/'decisions.jsonl'),
            source_manifest_sha256=sha(f/'source_sha256.json'),source_errors=[],evidence=[])
    assert len(verify_startup_failure(tmp_path,write_receipt()))==1
    rows[0]['command_vw']=[0.,.3]
    with pytest.raises(ValueError):verify_startup_failure(tmp_path,write_receipt())
    rows[0]['command_vw']=[0.,0.];rows.append(dict(rows[0],observation_sequence=1,observation_time_s=.1))
    with pytest.raises(ValueError):verify_startup_failure(tmp_path,write_receipt())
