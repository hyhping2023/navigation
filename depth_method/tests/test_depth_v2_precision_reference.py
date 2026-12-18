"""Keep measured near goals stable without extending data or motion authority."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import math
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_support_geometry import CurrentSupportGeometry
from femto_dev.stage2_docking3d import AnchoredSurfaceTracker,DockingCandidates
from femto_dev.stage2_slam import compose,move_points
from rgbd_v2.precision_reference import QualifiedGoalReference
from rgbd_v2.staged_approach import configure
from rgbd_v2.policy import DepthV2Policy
from rgbdnav.planning import advance,wrap
from test_depth_v2_sink_precision import confirmed_extent,fix,measured,precision_fixture

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_recovery_v10.json'

def fixture():
    c=load_nav3d(PROFILE);e,pose,d=confirmed_extent();e.config=c
    o=CurrentSupportGeometry(c,e.adapter,e.slam);o.extent=e;o.category='sink'
    o.source=dict(measured(1.3),anchor_id=0,source_pose=np.zeros(3),time_s=2.9,sequence=29,
        pose_budget=.01,consistent_observations=20);o.now=3.;o.budget=.02
    t=SimpleNamespace(config=c,category='sink',current_support=o,fix=fix(),slam=e.slam,
        confirmed=lambda now:True,precision_reference=None,departure_turn_settings=None)
    goal=np.array([.89,.1,0.]);assessment=dict(status='certified_endpoint',goal_se2=goal.tolist(),
        standoff_m=.12,tangent_offset_m=0.,route_certified=False,source_sequence=24,source_time_s=2.4)
    checker=SimpleNamespace(grid=SimpleNamespace(revision=1),assess=lambda q:dict(valid=True),
        diagnostic=lambda result:deepcopy(result),motion=lambda *a:True)
    ref=QualifiedGoalReference(c['development']['stage2_navigation']['depth_v2']['staged_approach']['qualified_goal_reference'])
    return c,t,o,e,ref,checker,goal,assessment

def commit():
    c,t,o,e,ref,checker,goal,a=fixture();assert ref.commit(t,np.zeros(3),goal,a)
    return c,t,o,e,ref,checker,goal,a

def test_small_fitting_changes_do_not_move_the_committed_goal_or_renew_source_times():
    c,t,o,e,r,checker,goal,a=commit();times=(r.reference['outer_time_s'],r.reference['extent_time_s'])
    o.source['surface'][0]+=.01;o.source['normal']=np.array([-math.cos(.02),-math.sin(.02)])
    o.now=20.;assessment,chosen=DockingCandidates(c).assess(t,checker,np.zeros(3))
    assert np.allclose(chosen,goal) and np.allclose(AnchoredSurfaceTracker.goal(t),goal)
    assert assessment['precision_reference_used'] and not assessment['route_certified']
    assert (r.reference['outer_time_s'],r.reference['extent_time_s'])==times
    assert r.last['extent_observation_age_s']==pytest.approx(17.6)
    assert not r.last['motion_authority'] and not r.last['writes_free_map']

def test_retained_goal_uses_a_new_current_map_certificate_not_its_old_proposal_certificate():
    c,t,o,e,r,checker,goal,a=commit()
    r.reference['assessment']['missing_volume']=dict(valid=True,map_revision=-1)
    checker.grid.revision=25
    checker.assess=lambda q:dict(valid=True,map_revision=25,query_pose_se2=q.tolist())
    assessment,chosen=r.assess(t,checker)
    assert assessment['map_revision']==assessment['missing_volume']['map_revision']==25
    assert assessment['missing_volume']['query_pose_se2']==chosen.tolist()

def test_reference_retains_the_original_uncertainty_budget_instead_of_restarting_at_commit():
    c,t,o,e,r,checker,goal,a=commit()
    assert r.reference['pose_budget']==.01 and o.budget==.02
    o.budget=.036
    assert r.assess(t,checker) is None and not r.active
    assert r.last['status']=='precision_reference_pose_budget_expired'

@pytest.mark.parametrize('age,valid',[(15.1,True),(44.9,True),(45.,True),(45.001,False)])
def test_new_bound_applies_to_original_data_and_cannot_be_renewed_by_selection(age,valid):
    c,t,o,e,r,checker,goal,a=commit();o.now=e.source['time_s']+age
    assert (r.assess(t,checker) is not None)==valid
    assert e.source['time_s']==pytest.approx(2.4) and r.reference['extent_time_s']==pytest.approx(2.4)

def test_first_commit_still_requires_the_original_fresh_qualification():
    c,t,o,e,r,checker,goal,a=fixture();o.now=18.
    assert o.planning_geometry(t.fix) is not None
    assert not r.commit(t,np.zeros(3),goal,a) and not r.active
    assert not r.ever_qualified

@pytest.mark.parametrize('kind,reason',[
    ('plane','plane_changed'),('normal','normal_changed'),('center','center_changed'),
    ('obstacle','current_endpoint_blocked'),('unknown','current_endpoint_blocked'),
    ('pose_budget','pose_budget_expired'),('negative_budget','pose_budget_expired'),
    ('no_outer','outer_unavailable'),('no_extent','extent_unavailable'),('category','wrong_category'),
    ('exit','current_exit_blocked')])
def test_material_changes_and_current_map_veto_immediately_deactivate_the_goal(kind,reason):
    c,t,o,e,r,checker,goal,a=commit()
    if kind=='plane':o.source['surface'][0]+=.03
    elif kind=='normal':o.source['normal']=np.array([-math.cos(.09),-math.sin(.09)])
    elif kind=='center':e.source['center'][1]=-.04
    elif kind in ['obstacle','unknown']:checker.assess=lambda q:dict(valid=False,reason=kind)
    elif kind=='pose_budget':o.budget=.036
    elif kind=='negative_budget':o.budget=-.001
    elif kind=='no_outer':o.association_geometry=lambda f:None
    elif kind=='no_extent':e.planning_center=lambda *a:None
    elif kind=='category':t.category='fridge'
    elif kind=='exit':t.departure_turn_settings=dict(angle_rad=math.pi/2,rate_rad_s=.2);checker.motion=lambda *a:False
    assert r.assess(t,checker) is None and not r.active and r.invalidated
    assert r.last['status']=='precision_reference_'+reason
    assert r.goal(t.slam) is None

def test_current_map_reselection_can_keep_qualified_original_geometry_without_refreshing_its_age():
    c,t,o,e,r,checker,goal,a=commit();o.now=20.
    r.invalidate('precision_reference_current_endpoint_blocked')
    outward=goal.copy();outward[0]-=.025
    assert r.commit(t,np.zeros(3),outward,dict(a,standoff_m=.145))
    assert r.commits==2 and r.reference['extent_time_s']==pytest.approx(2.4)
    assert r.reference['pose_budget']==.01
    assert np.allclose(r.goal(t.slam),outward)

def test_slam_correction_reexpresses_the_goal_and_its_support_in_the_same_frame():
    c,t,o,e,r,checker,goal,a=commit();delta=np.array([.2,-.1,.1])
    t.slam.source_pose=lambda anchor,pose:compose(delta,pose)
    for key in ['center','surface']:t.fix[key]=move_points(t.fix[key][None,:],delta)[0]
    rotation=np.array([[math.cos(.1),-math.sin(.1)],[math.sin(.1),math.cos(.1)]])
    t.fix['normal']=rotation@t.fix['normal']
    assessment,chosen=r.assess(t,checker)
    expected=move_points(np.array([[*goal[:2],0.]]),delta)[0,:2]
    assert np.allclose(chosen[:2],expected) and chosen[2]==pytest.approx(.1)
    assert r.reference['outer_time_s']==2.9 and r.reference['extent_time_s']==pytest.approx(2.4)

def test_noisy_current_normals_do_not_prevent_a_forward_only_precision_arrival():
    c,t,o,e,r,checker,goal,a=commit();p,calls=precision_fixture();p.settings=c['development']['stage2_navigation']
    p.close['yaw_tolerance_rad']=.012
    pose=goal.copy();pose[:2]-=[.18,.06];pose[2]=0.
    for i in range(350):
        angle=.02 if i%2 else -.02;o.source['normal']=np.array([-math.cos(angle),-math.sin(angle)])
        o.now=3.+i*.1
        assessment,chosen=r.assess(t,checker)
        assert np.allclose(chosen,goal)
        u=DepthV2Policy._precision(p,pose,chosen);assert 0<=u[0]<=.03 and abs(u[1])<=.2
        pose=advance(pose,u,.1)
        if abs(pose[0]-goal[0])<=.025 and abs(pose[1]-goal[1])<=.025 and abs(wrap(pose[2]))<=.012:break
    assert abs(pose[0]-goal[0])<=.025 and abs(pose[1]-goal[1])<=.025 and abs(wrap(pose[2]))<=.012

@pytest.mark.parametrize('key,value',[('maximum_original_age_s',120.),('maximum_initial_age_s',45.),
    ('maximum_relative_pose_budget_m',.1),('motion_authority',True),('writes_free_map',True)])
def test_reference_configuration_cannot_silently_expand_the_experiment(key,value):
    c=load_nav3d(PROFILE);c['development']['stage2_navigation']['depth_v2']['staged_approach']['qualified_goal_reference'][key]=value
    with pytest.raises(ValueError):configure(c)

def test_old_15_second_profile_keeps_its_original_extent_expiry():
    c,t,o,e,r,checker,goal,a=fixture()
    old=load_nav3d(PROFILE.with_name('femto_depth_v2_staged_recovery_v9.json'))
    e.config=old;o.config=old;o.now=18.
    assert e.planning_center(t.fix,18.,o.budget,np.array([-1.,0.])) is None
    assert o.association_geometry(t.fix) is None

def test_reference_cannot_remove_the_current_semantic_observation_gate():
    c=load_nav3d(PROFILE)
    c['development']['stage2_navigation']['depth_v2']['staged_approach'].pop('rescan_stale_identity_categories')
    with pytest.raises(ValueError):configure(c)

def test_new_revision_is_limited_to_the_original_two_synchronous_cases():
    from test_depth_v2_sync_functional_gate import runner
    c=runner.read(PROFILE);a=dict(scope=runner.SYNC_SINK_SCOPE,cases=list(runner.SYNC_SINK_CASES),candidate=c['revision'],duration_s=120,attempts_per_case=1,real_time_accepted=False)
    runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,list(runner.SYNC_SINK_CASES),120,c,False,a)
    with pytest.raises(ValueError):runner.validate_functional_scope(runner.SYNC_SINK_SCOPE,['door_cold_start_09'],120,c,False,a)
