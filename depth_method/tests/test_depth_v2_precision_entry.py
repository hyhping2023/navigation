"""The sideways near-counter failure needs an early certified normal entry."""
from pathlib import Path
from types import SimpleNamespace as NS
from copy import deepcopy
import math,json
import numpy as np
import pytest
from rgbd_v2.precision_entry import PrecisionEntry
from rgbdnav.planning import advance
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.staged_approach import configure

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v15.json'


def fixture():
    c=load_nav3d(PROFILE);s=c['development']['stage2_navigation']['depth_v2']['staged_approach']['precision_entry'];entry=PrecisionEntry(s)
    queries=[]
    def motion(p,v,t,**kw):queries.append((p.copy(),v.copy(),t,kw));return True
    ref=NS(active=True,commits=1)
    p=NS(staged_approach=NS(precision_reference=ref),checker=NS(motion=motion),grid=NS(revision=9),
         close=dict(lateral_tolerance_m=.025),goal_assessment={},arrival_frames=[1],_gate=lambda p,v:True)
    return entry,p,NS(time_s=10.),queries


def test_first_failed_lateral_approach_turns_toward_outward_entry_and_checks_whole_suffix():
    e,p,f,qs=fixture();pose=np.array([0.,-.19,0.]);goal=np.array([.28,0.,0.])
    v=e.command(p,f,pose,goal,True)
    assert v[0]==0 and v[1]>.0 and p.status=='depth_v2_precision_entry_turn_to_waypoint'
    assert len(qs)==4 and qs[2][1][0]==0 and qs[2][1][1]<0
    assert qs[-1][0][0]==pytest.approx(.20) and qs[-1][2]==pytest.approx(.08/.03)
    assert all(q[3]['evaluation_time_s']>f.time_s for q in qs)
    assert not p.arrival_frames and not p.action_audit['route_certified']

@pytest.mark.parametrize('veto',['turn','line','terminal_turn','normal_line','lease'])
def test_each_motion_or_native_lease_veto_stops_the_entry(veto):
    e,p,f,qs=fixture();index=['turn','line','terminal_turn','normal_line'].index(veto) if veto!='lease' else None
    count=[0]
    def motion(*a,**k):i=count[0];count[0]+=1;return i!=index
    p.checker.motion=motion
    if veto=='lease':p._gate=lambda *a:False
    assert np.array_equal(e.command(p,f,np.array([0.,-.19,0.]),np.array([.28,0.,0.]),True),[0,0])
    assert 'not_clear' in p.status


def test_entry_requires_braking_and_normal_alignment_before_final_advance():
    e,p,f,_=fixture();goal=np.array([.28,0.,0.]);pose=np.array([.20,0.,.5])
    assert not e.command(p,f,pose,goal,False).any() and e.phase=='move'
    v=e.command(p,f,pose,goal,True);assert e.phase=='align' and v[0]==0 and v[1]<0
    pose[2]=.02;assert not e.command(p,f,pose,goal,False).any() and e.phase=='align'
    assert not e.command(p,f,pose,goal,True).any() and e.phase=='ready'
    assert e.command(p,f,pose,goal,True) is None


def test_ready_entry_restarts_for_new_reference_or_lateral_drift():
    e,p,f,_=fixture();goal=np.array([.28,0.,0.]);pose=np.array([0.,0.,0.])
    assert e.command(p,f,pose,goal,True) is None
    p.staged_approach.precision_reference.commits=2
    pose[1]=-.10;assert e.command(p,f,pose,goal,True) is not None and e.commit==2 and e.phase=='move'
    p.staged_approach.precision_reference.active=False
    assert not e.command(p,f,pose,goal,True).any()


def test_entry_is_reexpressed_with_goal_instead_of_fixed_world_or_moving_start_prior():
    e,p,f,_=fixture();goal=np.array([.28,.15,.5]);q=e.waypoint(goal)
    assert np.allclose(q[:2],goal[:2]-.08*np.array([math.cos(.5),math.sin(.5)]))
    assert np.allclose(e.waypoint(goal+np.array([.1,.2,0.]))-q,[.1,.2,0.])

@pytest.mark.parametrize('key,value',[('outward_offset_m',.0),('requires_qualified_reference',False),('writes_free_map',True),('motion_authority',True)])
def test_entry_does_not_expand_evidence_or_motion_authority(key,value):
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['precision_entry'][key]=value
    with pytest.raises(ValueError):configure(c)


def test_v15_changes_only_explicit_entry_and_stricter_semantic_correspondence():
    new=json.loads(PROFILE.read_text());old=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v14.json').read_text())
    new.pop('revision');old.pop('revision');s=new['depth_v2']['staged_approach']
    s.pop('precision_entry');assert s['qualified_outer_correspondence'].pop('require_original_semantic_predicates') is True
    assert new==old


def test_normal_final_motion_keeps_original_lateral_and_yaw_tolerances():
    from rgbd_v2.policy import DepthV2Policy
    c=load_nav3d(PROFILE);s=c['development']['stage2_navigation'];entry=NS(phase='ready',settings={'categories':['sink']})
    p=NS(sink_precision=s['depth_v2']['staged_approach']['close_precision'],category='sink',settings=s,
         staged_approach=NS(precision_entry=entry),close=c['development']['close_approach'])
    p._gate_actions=lambda pose,goal,v,w:np.array([v,w])
    v=DepthV2Policy._precision(p,np.array([0.,-.01,0.]),np.array([.1,0.,0.]))
    assert v[0]>.0 and v[1]==0


def test_new_revision_remains_restricted_to_three_single_case_trials():
    from test_depth_v2_single_case_stability import inputs,runner
    d=inputs();d['settings']=json.loads(PROFILE.read_text());d['authorization']['candidate']=d['settings']['revision']
    runner.validate_functional_scope(**d)
    d['scope']=runner.SYNC_SINK_SCOPE;d['authorization']['scope']=d['scope'];d['names']=list(runner.SYNC_SINK_CASES);d['authorization']['cases']=d['names']
    with pytest.raises(ValueError):runner.validate_functional_scope(**d)

@pytest.mark.parametrize('kind',['finite_overlap','semantic_normal','centre_side'])
def test_current_correspondence_requires_all_original_semantic_predicates(kind):
    from test_depth_v2_outer_correspondence import setup
    from rgbd_v2.outer_correspondence import corresponding_outer_patch
    c,t,o,e,ref,checker,goal,points,context=setup();pose=np.array([.7,0.,0.])
    fix=deepcopy(t.fix)
    if kind=='finite_overlap':fix['finite_edge_tangent_interval_m']=[-.06,.06]
    elif kind=='semantic_normal':
        n=np.asarray(fix['normal']);a=.22;fix['normal']=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])@n
    else:fix['center']=np.asarray(context['surface'])+np.array([-.10,0.,0.])
    before=points.copy()
    assert corresponding_outer_patch(points,fix,pose,c,context) is not None
    c['development']['stage2_navigation']['depth_v2']['staged_approach']['qualified_outer_correspondence']['require_original_semantic_predicates']=True
    assert corresponding_outer_patch(points,fix,pose,c,context) is None
    assert np.array_equal(points,before)


def test_qualified_current_correspondence_reports_clipped_semantic_extent():
    from test_depth_v2_outer_correspondence import setup
    from rgbd_v2.outer_correspondence import corresponding_outer_patch
    c,t,o,e,ref,checker,goal,points,context=setup()
    c['development']['stage2_navigation']['depth_v2']['staged_approach']['qualified_outer_correspondence']['require_original_semantic_predicates']=True
    found=corresponding_outer_patch(points,t.fix,np.array([.7,0.,0.]),c,context)
    assert found['original_semantic_predicates_checked'] and found['finite_semantic_overlap_m']>.5
    assert ref.reference['outer_time_s']==2.9 and not found['free_space_authority']


def checkpoint_fixture():
    from rgbd_v2.staged_approach import StagedApproach
    profile=PROFILE.with_name('femto_depth_v2_staged_recovery_v16.json');c=load_nav3d(profile)
    settings=c['development']['stage2_navigation'];staged=StagedApproach(settings['depth_v2']['staged_approach'])
    staged.entered=0.;entry=staged.precision_entry;entry.commit=1;entry.checkpoint_identity_requested=False
    ref=staged.precision_reference;ref.active=True;ref.commits=1;ref.reference={'outer_sequence':29}
    p=NS(staged_approach=staged,category='sink',settings=settings,close=dict(lateral_tolerance_m=.025),
        checker=NS(motion=lambda *a,**k:True,assess=lambda *a,**k:{'valid':True}),grid=NS(revision=8),
        goal_assessment={},arrival_frames=[1],_gate=lambda *a:True,last_detection_s=9.)
    support=dict(qualified_outer_correspondence=True,correspondence_reference_sequence=29,time_s=9.9,sequence=99)
    return staged,p,NS(time_s=10.,sequence=100),support,np.array([0.,-.19,0.]),np.array([.28,0.,0.])


def test_started_entry_uses_current_depth_without_counterturning_for_a_transient_sam_miss():
    staged,p,f,support,pose,goal=checkpoint_fixture();original=deepcopy(staged.precision_reference.reference)
    v=staged.continue_entry_checkpoint(p,f,pose,goal,True,support,False)
    assert v[1]>0 and p.status=='depth_v2_precision_entry_turn_to_waypoint'
    e=staged.precision_entry.last
    assert e['qualified_identity_guidance'] and not e['semantic_current'] and not e['semantic_confirmation_refreshed']
    assert e['current_patch_sequence']==99 and e['original_refinement_deadline_s']==45.
    assert staged.entered==0 and staged.precision_reference.reference==original and p.last_detection_s==9.
    assert not p.arrival_frames

@pytest.mark.parametrize('kind',['not_started','inactive','wrong_reference','unqualified','stale','future_time','future_sequence','semantic_fresh'])
def test_checkpoint_does_not_supply_any_new_reference_or_stale_depth_authority(kind):
    staged,p,f,support,pose,goal=checkpoint_fixture();semantic=False
    if kind=='not_started':staged.precision_entry.commit=None
    elif kind=='inactive':staged.precision_reference.active=False
    elif kind=='wrong_reference':support['correspondence_reference_sequence']=28
    elif kind=='unqualified':support['qualified_outer_correspondence']=False
    elif kind=='stale':support['time_s']=f.time_s-p.settings['current_support_geometry']['maximum_age_s']-.001
    elif kind=='future_time':support['time_s']=10.1
    elif kind=='future_sequence':support['sequence']=101
    else:semantic=True
    assert staged.continue_entry_checkpoint(p,f,pose,goal,True,support,semantic) is None

@pytest.mark.parametrize('veto',['body','native_lease','remaining_turn'])
def test_checkpoint_keeps_current_body_and_actual_native_motion_vetoes(veto):
    staged,p,f,support,pose,goal=checkpoint_fixture()
    if veto=='body':p.checker.assess=lambda *a,**k:dict(valid=False)
    elif veto=='native_lease':p._gate=lambda *a:False
    else:p.checker.motion=lambda *a,**k:False
    assert not staged.continue_entry_checkpoint(p,f,pose,goal,True,support,False).any()


def test_checkpoint_stops_and_requests_fresh_identity_once_before_final_motion():
    staged,p,f,support,pose,goal=checkpoint_fixture();entry=staged.precision_entry;entry.phase='ready'
    for _ in range(2):
        assert not staged.continue_entry_checkpoint(p,f,pose,goal,True,support,False).any()
        assert p.status=='depth_v2_precision_entry_checkpoint_identity_hold'
        assert entry.last['phase']=='ready' and not entry.last['semantic_confirmation_refreshed']
        if p.last_detection_s==-math.inf:p.last_detection_s=10.
    assert p.last_detection_s==10. and entry.checkpoint_identity_requested
    assert staged.continue_entry_checkpoint(p,f,pose,goal,True,support,True) is None


def test_v16_adds_only_explicit_checkpoint_and_keeps_map_speed_deadlines_and_original_scoring():
    profile=PROFILE.with_name('femto_depth_v2_staged_recovery_v16.json');new=json.loads(profile.read_text());old=json.loads(PROFILE.read_text())
    new.pop('revision');old.pop('revision');new['depth_v2']['staged_approach'].pop('qualified_entry_checkpoint')
    assert new==old

@pytest.mark.parametrize('key,value',[('requires_fresh_qualified_outer',False),('uses_original_support_age_limit',False),('requires_fresh_identity_to_start',False),('requires_fresh_identity_at_checkpoint',False),('refreshes_semantic_identity',True)])
def test_checkpoint_configuration_cannot_relax_depth_evidence_or_final_confirmation(key,value):
    c=load_nav3d(PROFILE.with_name('femto_depth_v2_staged_recovery_v16.json'))
    c['development']['stage2_navigation']['depth_v2']['staged_approach']['qualified_entry_checkpoint'][key]=value
    with pytest.raises(ValueError):configure(c)


def test_v16_keeps_the_same_single_case_and_no_retry_scope():
    from test_depth_v2_single_case_stability import inputs,runner
    d=inputs();d['settings']=json.loads(PROFILE.with_name('femto_depth_v2_staged_recovery_v16.json').read_text());d['authorization']['candidate']=d['settings']['revision']
    runner.validate_functional_scope(**d)
    d['scope']=runner.SYNC_SINK_SCOPE;d['authorization']['scope']=d['scope'];d['names']=list(runner.SYNC_SINK_CASES);d['authorization']['cases']=d['names']
    with pytest.raises(ValueError):runner.validate_functional_scope(**d)
