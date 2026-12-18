"""Identity, staging space and current observed support are distinct contracts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.stage2_targets import FiniteSurfaceTracker
from femto_dev.stage2_support_geometry import CurrentSupportGeometry
from rgbdnav.contracts import base_from_optical,transform,pose_matrix
from rgbd_v2.staged_approach import StagedApproach,outer_support_patch,configure

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_staged_approach_v1.json'


def config():return load_nav3d(PROFILE)


def measured_fix():
    return dict(center=np.array([1.85,0.,.96]),surface=np.array([1.8,0.,.95]),
        normal=np.array([-1.,0.]),finite_edge_tangent_interval_m=[-.3,.3],
        surface_source_height_range_m=[.9,1.3],finite_surface_validated=True,
        time_s=1.,sequence=10)


def facade(x,z0=.75,z1=.83):
    y,z=np.meshgrid(np.linspace(-.3,.3,70),np.linspace(z0,z1,15))
    return np.column_stack((np.full(y.size,x),y.ravel(),z.ravel()))


def test_obstacle_does_not_prevent_initial_identity_confirmation_or_erase_it():
    c=config();y,z=np.meshgrid(np.linspace(-.2,.2,28),np.linspace(.66,.86,28))
    world=np.column_stack((np.full(y.size,1.5),y.ravel(),z.ravel()))
    cloud=transform(world,np.linalg.inv(base_from_optical(c['camera'])))
    vv,uu=np.meshgrid(np.arange(2,30),np.arange(2,30),indexing='ij');uv=np.column_stack((uu.ravel(),vv.ravel()))
    adapter=SimpleNamespace(project=lambda f:(None,cloud,None,None,None,uv,np.ones(len(cloud),bool)))
    tracker=FiniteSurfaceTracker(c,'board',adapter);tracker.endpoint_obstacle_count=lambda pose:8
    mask=np.zeros((32,32),bool);mask[2:30,2:30]=True
    detection=dict(mask=mask,score=.9,surfaces=[dict(mask=mask,score=.9)])
    for seq in range(4):
        tracker.update_native(SimpleNamespace(sequence=seq,time_s=seq*.5,rgb=np.zeros((32,32,3))),np.zeros(3),[detection])
        if seq<2:assert not tracker.complete_anchor
        else:assert tracker.complete_anchor
    assert tracker.fix['endpoint_occupied_voxels_at_observation']==8
    assert len(tracker.observations)==4
    other=deepcopy(tracker.fix);other['center'][0]+=2
    assert tracker._select_surface_option([other],SimpleNamespace(sequence=4,time_s=2.)) is None
    assert tracker.complete_anchor and tracker.fix['sequence']==3
    assert not tracker.confirmed(5.)  # Occupancy is decoupled, not evidence age.


def test_outer_table_front_updates_geometry_even_when_semantics_are_fresh():
    c=config();fix=measured_fix();p=c['development']['stage2_navigation']['current_support_geometry']
    cloud=np.concatenate((facade(1.8,.9,1.02),facade(1.63)))
    fit=outer_support_patch(cloud,fix,np.zeros(3),c,p)
    assert fit is not None and fit['surface'][0]==pytest.approx(1.63)
    assert fit['outward_shift_m']==pytest.approx(.17)
    observer=CurrentSupportGeometry(c,None,SimpleNamespace(source_pose=lambda a,q:q))
    observer.source=dict(fit,anchor_id=0,source_pose=np.zeros(3),time_s=1.1,sequence=11,pose_budget=0.)
    observer.now=1.1;observer.budget=0.
    result=observer.planning_geometry(fix)
    assert result['surface'][0]==pytest.approx(1.63) and result['sequence']==11
    assert fix['time_s']==1. and fix['surface'][0]==1.8
    observer.now=1.8;assert observer.planning_geometry(fix) is None


@pytest.mark.parametrize('kind',['floor','too_far_forward','disjoint','wrong_normal'])
def test_unassociated_points_cannot_create_a_docking_surface(kind):
    c=config();fix=measured_fix();points=facade(1.63)
    if kind=='floor':points[:,2]=0.
    elif kind=='too_far_forward':points[:,0]=1.3
    elif kind=='disjoint':points[:,1]+=1.
    else:points[:,[0,1]]=points[:,[1,0]]
    assert outer_support_patch(points,fix,np.zeros(3),c,c['development']['stage2_navigation']['current_support_geometry']) is None


def policy_fixture():
    c=config();settings=c['development']['stage2_navigation'];staged=StagedApproach(settings['depth_v2']['staged_approach'])
    final=np.array([1.,0.,0.]);staging=np.array([.62,0.,0.])
    target=SimpleNamespace(complete_anchor=True,fix=measured_fix(),goal=lambda:final.copy(),
        candidate_pose=lambda distance,offset:np.array([1.12-distance,offset,0.]),
        current_support=SimpleNamespace(planning_geometry=lambda fix:None))
    checker=SimpleNamespace(assess=lambda q:dict(valid=True),motion=lambda q,u,t:True)
    p=SimpleNamespace(category='fridge',target=target,settings=settings,checker=checker,view=None,view_total_s=0.,
        pending_observation=None,preemptive_stop=None,route=None,semantic_search_state=None,
        continuous_transit=None,stage=2,grid=SimpleNamespace(geometry_epoch=1,revision=1),
        arrival_frames=[],last_detection_s=1.,terminal=False,_gate=lambda q,u:True,
        docking_candidates=SimpleNamespace(assess=lambda *a:(dict(status='rejected_obstacle'),final)))
    return staged,p,staging


def test_handover_leaves_half_metre_and_does_not_require_blocked_final_endpoint():
    s,p,pose=policy_fixture();frame=SimpleNamespace(time_s=2.,sequence=20)
    assert not s.travel_override(p,frame,pose,False).any() and p.stage==2
    assert not s.travel_override(p,frame,pose,True).any() and p.stage==3
    assert s.last['estimated_front_gap_m']==pytest.approx(.5)
    assert s.last['turn_sweep_checked'] and not s.last['final_endpoint_required_for_handover']


def test_handover_requires_room_for_the_actual_turn_not_only_a_free_endpoint():
    s,p,pose=policy_fixture();p.checker.motion=lambda *a:False
    s.travel_override(p,SimpleNamespace(time_s=2.,sequence=20),pose,True)
    assert p.stage==2 and p.status=='depth_v2_staging_turn_space_unavailable'


def test_all_forward_approach_branches_stop_at_staging_boundary():
    s,p,pose=policy_fixture();pose[0]+=.04
    assert not s.guard_transit(p,SimpleNamespace(time_s=2.),pose,np.array([.12,0.])).any()
    assert p.stage==2


def test_refinement_waits_for_distinct_stopped_depth_then_keeps_ownership_of_blocked_endpoint():
    s,p,pose=policy_fixture();s.travel_override(p,SimpleNamespace(time_s=2.,sequence=20),pose,True)
    for _ in range(4):s.align(p,SimpleNamespace(time_s=2.1,sequence=21),pose,True)
    assert len(s.hold)==1 and p.status=='depth_v2_precision_fresh_depth_hold'
    for seq in (22,23,24,25):s.align(p,SimpleNamespace(time_s=seq*.1,sequence=seq),pose,True)
    assert p.stage==3 and p.status=='depth_v2_precision_observe_support'
    assert p.goal_assessment['status']=='rejected_obstacle' and not p.terminal
    p.grid.geometry_epoch+=1
    s.align(p,SimpleNamespace(time_s=2.6,sequence=26),pose,True)
    assert len(s.hold)==1 and p.status=='depth_v2_precision_fresh_depth_hold'


def test_stale_identity_and_timeout_cannot_be_hidden_by_new_depth():
    s,p,pose=policy_fixture();s.entered=2.;p.stage=3
    p.target.complete_anchor=False
    assert not s.align(p,SimpleNamespace(time_s=3.,sequence=30),pose,True).any()
    assert p.status=='depth_v2_precision_target_reobservation'
    s.align(p,SimpleNamespace(time_s=48.,sequence=480),pose,True)
    assert p.terminal and p.status=='depth_v2_precision_observation_timeout'


def test_new_contract_cannot_enable_unknown_space_reverse_or_excessive_staging():
    c=config()
    for key,value in [('writes_free_map',True),('reverse_allowed',True),('front_standoff_m',.1)]:
        changed=deepcopy(c);changed['development']['stage2_navigation']['depth_v2']['staged_approach'][key]=value
        with pytest.raises(ValueError):configure(changed)
    assert 'staged_approach' not in load_nav3d()['development']['stage2_navigation'].get('depth_v2',{})


def test_three_consistent_outer_measurements_can_remain_a_bounded_goal_reference():
    c=load_nav3d(PROFILE.with_name('femto_depth_v2_staged_approach_v2.json'))
    fix=measured_fix();observer=CurrentSupportGeometry(c,None,SimpleNamespace(source_pose=lambda a,q:q))
    fit=outer_support_patch(facade(1.63),fix,np.zeros(3),c,observer.settings)
    observer.source=dict(fit,anchor_id=0,source_pose=np.zeros(3),time_s=1.,sequence=10,pose_budget=.01,
        consistent_observations=2)
    observer.now=8.;observer.budget=.012
    assert observer.planning_geometry(fix) is None
    observer.source['consistent_observations']=3
    result=observer.planning_geometry(fix)
    assert result['surface'][0]==pytest.approx(1.63) and result['retained_measured_geometry']
    assert result['sequence']==10 and result['time_s']==1. and result['observation_age_s']==7.
    assert not result['free_space_authority'] and not result['semantic_confirmation_refreshed']
    observer.budget=.036;assert observer.planning_geometry(fix) is None
    observer.budget=.012;observer.now=16.01;assert observer.planning_geometry(fix) is None


def test_new_semantic_confirmation_cannot_extend_retained_surface_age():
    c=load_nav3d(PROFILE.with_name('femto_depth_v2_staged_approach_v2.json'))
    fix=measured_fix();observer=CurrentSupportGeometry(c,None,SimpleNamespace(source_pose=lambda a,q:q))
    fit=outer_support_patch(facade(1.63),fix,np.zeros(3),c,observer.settings)
    observer.source=dict(fit,anchor_id=0,source_pose=np.zeros(3),time_s=1.,sequence=10,pose_budget=0.,consistent_observations=5)
    fix.update(time_s=20.,sequence=200,geometry_source_time_s=20.)
    observer.now=20.;observer.budget=.001
    assert observer.planning_geometry(fix) is None
    assert observer.source['time_s']==1. and observer.source['sequence']==10


def test_precision_cannot_claim_arrival_from_a_blocked_current_body_pose():
    s,p,pose=policy_fixture();p.stage=3;s.entered=1.;s.epoch=1;s.hold=[(10,1.),(12,1.2),(14,1.4)]
    p.target.current_support.planning_geometry=lambda f:dict(sequence=10)
    p.docking_candidates.assess=lambda *a:(dict(status='certified_endpoint'),pose)
    p.checker.assess=lambda q:dict(valid=False)
    assert not s.align(p,SimpleNamespace(time_s=2.,sequence=20),pose,True).any()
    assert p.status=='depth_v2_precision_current_body_not_clear' and not p.terminal and p.stage==3


def test_retained_geometry_does_not_authorize_unbounded_memory():
    c=load_nav3d(PROFILE.with_name('femto_depth_v2_staged_approach_v2.json'))
    p=c['development']['stage2_navigation']['depth_v2']['staged_approach']
    p['retained_outer_geometry_s']=60.
    with pytest.raises(ValueError):configure(c)


def test_real_reobservation_after_a_short_occlusion_preserves_established_surface_consistency():
    c=load_nav3d(PROFILE.with_name('femto_depth_v2_staged_approach_v2.json'))
    fix=measured_fix();pose=np.array([1.1,0.,0.]);points=facade(1.63)
    cloud=transform(points,np.linalg.inv(pose_matrix(pose)@base_from_optical(c['camera'])))
    observer=CurrentSupportGeometry(c,SimpleNamespace(project=lambda f:(None,cloud,None,None,None,None,None)),
        SimpleNamespace(anchor_id=0,source_pose=lambda a,q:q))
    for seq,t in [(10,1.),(12,1.2),(14,1.4),(30,3.)]:
        assert observer.update(SimpleNamespace(time_s=t,sequence=seq),pose,fix,'fridge',True,.01)
    assert observer.source['consistent_observations']==4
    observer.now=8.
    g=observer.planning_geometry(fix)
    assert g['sequence']==30 and g['time_s']==3. and g['retained_measured_geometry']
    assert observer.update(SimpleNamespace(time_s=19.,sequence=190),pose,fix,'fridge',True,.01)
    assert observer.source['consistent_observations']==1  # The 15 s bound expired.
