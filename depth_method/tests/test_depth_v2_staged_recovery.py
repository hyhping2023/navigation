"""Regressions from the batch: outward staging, clipped furniture, and lifecycle."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json,math,os,subprocess,sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d,Nav3DPolicy
from femto_dev.stage2_targets import FiniteSurfaceTracker
from femto_dev.inference import FileSemanticDetector
from rgbdnav.contracts import base_from_optical,transform
from rgbd_v2.staged_approach import StagedApproach,configure
from test_depth_v2_staged_approach import policy_fixture
from test_stage2_bearings import setup,observe

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'depth_method/scripts'))
import run_nav3d_development as runner
import native_process_lifecycle as lifecycle
PROFILE=ROOT/'depth_method/config/femto_depth_v2_staged_recovery_v1.json'


def fixture():
    _,p,pose=policy_fixture();p.settings=load_nav3d(PROFILE)['development']['stage2_navigation']
    s=StagedApproach(p.settings['depth_v2']['staged_approach'])
    pose[:]=[.7424,-.2229,math.radians(110.617)]
    return s,p,pose,SimpleNamespace(time_s=2.,sequence=20)


def test_inside_boundary_outward_motion_is_limited_and_recovers_without_erasing_route():
    s,p,pose,f=fixture();p.route={'certified':True}
    command=s.guard_transit(p,f,pose,np.array([.12,0.]))
    assert command[0]==.06 and p.route is not None
    diag=s.last['outward_boundary_recovery']
    assert diag['current_gap_m']<diag['future_gap_m']<.44 and diag['accepted']


@pytest.mark.parametrize('kind',['inward','inward_then_outward','blocked','lease_rejected'])
def test_outward_exception_never_allows_inward_sweep_or_failed_motion_gate(kind):
    s,p,pose,f=fixture();u=np.array([.06,0.])
    if kind=='inward':pose[2]=0.
    elif kind=='inward_then_outward':pose[2]=math.pi/2-.02;u[1]=.3
    elif kind=='blocked':p.checker.motion=lambda *a:False
    else:p._gate=lambda *a:False
    assert not s.guard_transit(p,f,pose,u).any()
    assert p.status=='depth_v2_staging_boundary_brake'


def test_approaching_from_outside_still_stops_at_original_boundary():
    s,p,pose,f=fixture();pose[:]=[.66,0.,0.]
    assert not s.guard_transit(p,f,pose,np.array([.12,0.])).any()


def test_staging_turn_room_failure_replans_instead_of_claiming_handover():
    s,p,pose,f=fixture();pose[:]=[.70,0.,0.];p.checker.motion=lambda *a:False
    assert s.travel_override(p,f,pose,True) is None
    assert p.stage==2 and not s.last.get('turn_sweep_checked',False)


@pytest.mark.parametrize('field,value',[('maximum_speed_m_s',.12),('horizon_s',.1),('minimum_gain_m',0.)])
def test_recovery_contract_cannot_silently_expand(field,value):
    c=load_nav3d(PROFILE)
    c['development']['stage2_navigation']['depth_v2']['staged_approach']['outward_boundary_recovery'][field]=value
    with pytest.raises(ValueError):configure(c)


def tracker_fixture(crop='top',category='fridge',new=True):
    c=load_nav3d(PROFILE if new else PROFILE.with_name('femto_depth_v2_staged_approach_v2.json'))
    y,z=np.meshgrid(np.linspace(-.2,.2,28),np.linspace(.66,.86,28))
    world=np.column_stack((np.full(y.size,1.5),y.ravel(),z.ravel()))
    cloud=transform(world,np.linalg.inv(base_from_optical(c['camera'])))
    vv,uu=np.meshgrid(np.arange(28),np.arange(2,30),indexing='ij')
    if crop=='bottom':vv+=4
    if crop=='left':uu-=2
    uv=np.column_stack((uu.ravel(),vv.ravel()))
    adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,np.ones(len(cloud),bool)))
    mask=np.zeros((32,32),bool);mask[vv,uu]=True
    d=dict(mask=mask,score=.9,surfaces=[dict(mask=mask,score=.9)])
    return FiniteSurfaceTracker(c,category,adapter),d


@pytest.mark.parametrize('crop,category,new,accepted',[
    ('top','fridge',True,True),('top','fridge',False,False),('left','fridge',True,False),
    ('bottom','fridge',True,False),('top','board',True,False),('top','sink',True,False)])
def test_only_top_clipped_fridge_can_establish_finite_horizontal_identity(crop,category,new,accepted):
    t,d=tracker_fixture(crop,category,new)
    for i in range(3):
        t.update_native(SimpleNamespace(sequence=i,time_s=i*.5,rgb=np.zeros((32,32,3))),np.zeros(3),[d])
        if i<2:assert not t.complete_anchor
    assert t.complete_anchor==accepted
    if accepted:
        assert t.fix['cropped'] and t.fix['finite_surface_validated']
        assert t.association_diagnostics['accepted_top_crop']


@pytest.mark.parametrize('category',['fridge','sink'])
def test_bearing_guidance_applies_to_all_targets_but_still_needs_current_gate(category,monkeypatch):
    c,g,m,rgb,d=setup();c['development']['stage2_navigation']['semantic_search']['categories']=['board','fridge','sink']
    p=Nav3DPolicy(c,category);p.stage=2;p.target_bearings=m
    observe(m,rgb,d,0.,0);observe(m,rgb,d,.5,5)
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p.checker,'motion',lambda *a,**k:True)
    monkeypatch.setattr(p,'_gate',lambda *a,**k:False)
    assert p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),True) is None
    m.next_attempt_s=-1.;m.last_attempted_sequence=-1
    monkeypatch.setattr(p,'_gate',lambda *a,**k:True)
    request=p._semantic_search_guidance(SimpleNamespace(time_s=.5),np.zeros(3),True)
    assert request['goal'][2]>0 and not request['goal'][:2].any()
    assert p.target.fix is None and not p.target.complete_anchor


def test_search_context_transport_does_not_become_target_or_docking_surface(tmp_path):
    f=tmp_path/'inference';f.mkdir();shape=(16,16);mask=np.ones(shape,bool)
    np.savez(f/'000001.response.npz',masks=np.empty((0,*shape),bool),scores=[],
        surface_masks=np.empty((0,*shape),bool),surface_scores=[],context_masks=[mask],context_scores=[.9])
    detector=FileSemanticDetector(f)
    frame=SimpleNamespace(sequence=1,time_s=.1,rgb=np.zeros((*shape,3),np.uint8))
    assert detector.detect(frame,'sink')==[]
    assert len(detector.last_surfaces)==1 and detector.last_surfaces[0]['search_only']
    np.savez(f/'000002.response.npz',masks=[mask],scores=[.9],
        surface_masks=np.empty((0,*shape),bool),surface_scores=[],context_masks=[mask],context_scores=[.9])
    frame.sequence=2
    assert detector.detect(frame,'sink')[0]['surfaces']==[]


def test_slow_launcher_remains_supervised_and_sam_is_not_stopped(tmp_path):
    clock=[0.];records=[]
    def sleep(dt):
        clock[0]+=50
        if clock[0]==300:(tmp_path/'result.json').write_text('{"outcome":"completed"}')
    def forbidden(*a):raise AssertionError('Live client prematurely stopped')
    result=runner.supervise_native_case('case',tmp_path,SimpleNamespace(poll=lambda:None),
        SimpleNamespace(poll=lambda:None),forbidden,records.append,lambda:clock[0],sleep)
    assert result['outcome']=='completed'
    assert records[-1]['events'][0]['threshold_s']==240
    assert records[-1]['events'][0]['continued_same_instance']


def test_loading_watchdog_confirms_owned_client_stop_before_return(tmp_path):
    clock=[0.];stops=[]
    def sleep(dt):clock[0]+=100
    def stop(request):stops.append(request);return dict(confirmed_quiescent=True)
    launch=SimpleNamespace(poll=lambda:None,wait=lambda timeout:0)
    result=runner.supervise_native_case('case',tmp_path,launch,SimpleNamespace(poll=lambda:None),
        stop,lambda data:None,lambda:clock[0],sleep)
    assert result['infrastructure_failure']=='native_loading_deadline_no_auto_retry' and stops==[True]


def test_lifecycle_stops_only_matching_process_and_ignores_reused_pid(tmp_path):
    env=dict(os.environ,FEMTO_STARTUP_OUTPUT=str(tmp_path.resolve()))
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],env=env,start_new_session=True)
    try:
        r=lifecycle.receipt(child.pid);r['start_ticks']+=1
        (tmp_path/'launch.json').write_text(json.dumps(r))
        assert lifecycle.inspect_or_stop(tmp_path)['confirmed_quiescent'] and child.poll() is None
        (tmp_path/'launch.json').write_text(json.dumps(lifecycle.receipt(child.pid)))
        assert len(lifecycle.inspect_or_stop(tmp_path)['active'])==1
        assert lifecycle.inspect_or_stop(tmp_path,True)['confirmed_quiescent']
        child.wait(timeout=5)
    finally:
        if child.poll() is None:child.terminate();child.wait(timeout=5)


def recovery_scope():
    settings=runner.read(PROFILE);names=list(runner.SYNC_RECOVERY_CASES)
    return dict(scope=runner.SYNC_RECOVERY_SCOPE,names=names,duration=120.,settings=settings,
        register_experiment=False,authorization=dict(scope=runner.SYNC_RECOVERY_SCOPE,cases=names.copy(),
            candidate=settings['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False))


def test_recovery_scope_is_separate_and_old_two_case_scope_stays_restricted():
    v=recovery_scope();runner.validate_functional_scope(**v)
    v['scope']=runner.SYNC_RAY_SCOPE;v['authorization']['scope']=v['scope']
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)
    v['names']=list(runner.SYNC_RAY_CASES);v['authorization']['cases']=v['names'].copy()
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)


@pytest.mark.parametrize('kind',['unknown_case','duplicate','duration','realtime','old_candidate','control'])
def test_recovery_scope_cannot_expand_cases_or_execution_authority(kind):
    v=recovery_scope()
    if kind=='unknown_case':v['names'][0]='door_cold_start_05'
    elif kind=='duplicate':v['names'][0]=v['names'][1]
    elif kind=='duration':v['duration']=150.
    elif kind=='realtime':v['authorization']['real_time_accepted']=True
    elif kind=='old_candidate':v['settings']['revision']='rgbd-v2-staged-approach-dev-v2'
    else:v['settings']['depth_v2']['system']={'enabled':True}
    with pytest.raises(ValueError):runner.validate_functional_scope(**v)
