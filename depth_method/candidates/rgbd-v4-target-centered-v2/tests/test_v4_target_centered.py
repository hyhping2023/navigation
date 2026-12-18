"""V4 task behaviour, source provenance and unchanged physical authority."""
import copy
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v4 import REVISION,configuration
from rgbd_v4.policy import TargetCenteredPolicy
from rgbd_v4.target import TargetTrack,mask_bounds,base_points,world_points
from rgbd_v4.approach import arrival,Confirmation,measured_gap,front_bounds
from rgbd_v4.localization import partitions,checked_fit
from rgbd_v4.receiver import V4Receiver
from rgbdnav.contracts import base_from_optical,transform


@pytest.fixture
def config(monkeypatch):
    import sys
    from femto_dev.synchronous_execution import REMOVED_MODULES
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(Path(configuration.__file__).parents[1]/'config/femto_depth_v4_target_centered_v2.json')


@pytest.fixture
def policy(config):return TargetCenteredPolicy(config,'board')


def live(**kw):return dict(valid=True,horizontal_complete=True,source_age_s=0.,center_error=0.,source_sequence=1,**kw)
def gap(**kw):return dict(valid=True,associated_with_target=True,front_gap_m=.2,**kw)


def test_new_generation_does_not_construct_precision_dock_components(policy):
    assert policy.settings['revision']==REVISION
    assert not any(hasattr(policy,n) for n in ['frontal','approach_reference','practical_dock','body_planner','observation_planner'])
    assert not hasattr(policy.target,'current_support')
    assert policy.radius==pytest.approx(.43777456082417926)


def test_oblique_target_can_arrive_without_normal_or_lateral_pose(config):
    a=arrival(live(),gap(),config['development']['stage2_navigation']['v4'])
    assert a['eligible'] and not a['surface_normal_checked'] and not a['exact_lateral_pose_checked']


@pytest.mark.parametrize('field,value',[
    ('valid',False),('horizontal_complete',False),('source_age_s',1.1),('source_age_s',float('inf')),('center_error',.051)])
def test_arrival_requires_current_uncropped_centered_target(config,field,value):
    observation=live();observation[field]=value
    assert not arrival(observation,gap(),config['development']['stage2_navigation']['v4'])['eligible']


@pytest.mark.parametrize('field,value',[
    ('valid',False),('associated_with_target',False),('front_gap_m',.149),('front_gap_m',.301),('front_gap_m',float('nan'))])
def test_near_unrelated_obstacle_cannot_complete_target(config,field,value):
    measurement=gap();measurement[field]=value
    assert not arrival(live(),measurement,config['development']['stage2_navigation']['v4'])['eligible']


def test_confirmation_requires_stopping_duration_and_distinct_sources(config):
    p=config['development']['stage2_navigation']['v4'];c=Confirmation(p)
    assert not c.update(1.,True,dict(eligible=True),live())
    assert not c.update(1.6,True,dict(eligible=True),live())
    other=live();other['source_sequence']=2
    assert c.update(1.7,True,dict(eligible=True),other)
    assert not c.update(1.8,False,dict(eligible=True),other)
    assert c.since is None


def test_confirmation_resets_after_uncentered_observation(config):
    c=Confirmation(config['development']['stage2_navigation']['v4'])
    c.update(1.,True,dict(eligible=True),live())
    c.update(1.5,True,dict(eligible=False),live())
    assert c.since is None and not c.sources


def test_mask_vertical_crop_does_not_require_full_shape():
    mask=np.zeros((100,200),bool);mask[:80,80:120]=True
    b=mask_bounds(mask)
    assert b['crop']['top'] and b['horizontal_complete'] and b['center_x']==pytest.approx(.5)


@pytest.mark.parametrize('side',['left','right'])
def test_horizontal_crop_is_explicit_and_not_a_new_full_center(side):
    mask=np.zeros((100,200),bool);mask[20:80,:60] = side=='left';mask[20:80,140:]=side=='right'
    b=mask_bounds(mask)
    assert b['crop'][side] and not b['horizontal_complete']


def test_mask_center_uses_extent_not_pixel_area():
    mask=np.zeros((100,200),bool);mask[20:80,80:85]=True;mask[20:30,80:120]=True
    assert abs(mask_bounds(mask)['center_x']-.5)<.03


def test_current_pose_projection_preserves_physical_target():
    p=np.array([[1.,.1,.8],[.5,-.2,.4]]);pose=np.array([2.,1.,.7])
    assert np.allclose(base_points(world_points(p,pose),pose),p)


def setup_track(config,points):
    n=len(points);h,w=100,200
    adapter=SimpleNamespace(rgb_from_depth=np.eye(4),kr=np.array([[100.,0,100.],[0,100.,50.],[0,0,1.]]))
    optical=transform(points,np.linalg.inv(base_from_optical(config['camera'])))
    pixels=np.column_stack((np.linspace(85,114,n),np.full(n,50.)))
    adapter.project=lambda f:(None,optical,None,None,None,pixels,np.ones(n,bool))
    slam=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:np.asarray(p))
    tracker=TargetTrack(config,'board',adapter,slam)
    frame=SimpleNamespace(rgb=np.zeros((h,w,3),np.uint8),sequence=1,time_s=1.)
    mask=np.zeros((h,w),bool);mask[30:70,80:120]=True
    return tracker,frame,mask


def test_first_mask_depth_can_lock_identity_without_surface(config):
    points=np.tile([1.,0.,.8],(100,1));t,f,m=setup_track(config,points)
    assert t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    assert t.fix['depth_points']>=20 and 'normal' not in t.fix and t.confirmed(1.1)


def test_repeated_source_cannot_refresh_target_time(config):
    t,f,m=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    f.time_s=2.
    assert not t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    assert t.fix['time_s']==1.


def test_horizontal_crop_does_not_refresh_locked_reference(config):
    t,f,m=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    assert t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    old=t.center().copy();f.sequence=2;f.time_s=1.5;m[30:70,:100]=True
    assert not t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    assert t.fix['time_s']==1. and np.allclose(t.center(),old)


def test_target_identity_does_not_switch_to_distant_instance(config):
    t,f,m=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    assert t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    f.sequence=2;f.time_s=1.5
    assert not t.update_native(f,np.array([2.,0.,0.]),[dict(mask=m,score=.99)])
    assert t.fix['sequence']==1


def test_actual_source_anchor_is_retained_for_later_graph_changes(config):
    t,f,m=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    assert t.update_native(f,np.zeros(3),[dict(mask=m,score=.99)],anchor=7,source_pose=[.1,.2,.3])
    assert t.source['anchor']==7 and np.allclose(t.source['pose'],[.1,.2,.3])


def test_low_floor_is_excluded_from_body_height_gap(config):
    front,_=front_bounds(config)
    floor=np.tile([front+.02,0.,0.],(100,1));table=np.tile([front+.20,0.,.85],(100,1))
    points=np.vstack((floor,table));optical=transform(points,np.linalg.inv(base_from_optical(config['camera'])))
    adapter=SimpleNamespace(project=lambda f:(None,optical,None,None,None,None,None))
    r=measured_gap(SimpleNamespace(time_s=1.),adapter,config,dict(point_base=[front+.25,0.,.87]))
    assert r['front_gap_m']==pytest.approx(.2) and r['points']==100
    assert r['associated_with_target']


def test_overhead_points_do_not_project_into_forward_obstacle_gap(config):
    front,_=front_bounds(config)
    points=np.tile([front+.05,0.,1.8],(100,1));optical=transform(points,np.linalg.inv(base_from_optical(config['camera'])))
    adapter=SimpleNamespace(project=lambda f:(None,optical,None,None,None,None,None))
    assert not measured_gap(SimpleNamespace(time_s=1.),adapter,config,dict(point_base=[1,0,.8]))['valid']


def test_dense_partitions_are_disjoint_and_cover_all_points():
    rng=np.random.default_rng(42);points=rng.normal(size=(200,3));normal=np.ones_like(points)
    parts=partitions(points,normal)
    a={tuple(p) for p in parts[0][0]};b={tuple(p) for p in parts[1][0]}
    assert not(a&b) and len(a|b)==len(points) and min(len(a),len(b))>50


def test_dense_validation_keeps_original_reverse_cycle_limit(monkeypatch):
    import rgbd_v4.localization as m
    calls=[]
    def fit(s,t,n):
        calls.append(1)
        return np.eye(2),np.array([.02,0.]),100,.001
    monkeypatch.setattr(m,'fit_depth_se2_clouds',fit)
    points=np.ones((100,3));result,detail=checked_fit(points,points,points,points,{})
    assert result is None and not detail['accepted'] and len(calls)==2


def test_new_arrival_protocol_does_not_change_height_map(config):
    nav=config['development']['stage2_navigation'];p=nav['depth_v2']['full_height_map']
    assert p['free_rule']=='measured_ray_crosses_column_endpoint_outside_column'
    assert config['robot']['obstacle_margin_m']==.04
    assert not nav['unknown_traversable'] and not nav['reverse_allowed']


def test_new_generation_budget_and_native_snapshot_are_explicit(config,tmp_path,monkeypatch):
    root=Path(configuration.__file__).parents[2]
    def module(name):
        p=root/'depth_method/scripts'/name;spec=importlib.util.spec_from_file_location('v4_'+p.stem,p)
        m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    budget=module('navigation_budget_contract.py')
    release=dict(selected_version=REVISION,multi_goal_budget_user_authorized=True,navigation_budget_contract=budget.CONTRACT)
    assert budget.navigation_budget(release,[dict(id='a'),dict(id='b',warmup_required=True)])==dict(a=120.,b=240.)
    launcher=module('launch_femto_nav3d.py')
    registration=tmp_path/'our_method/docs/v8final_registration_20261029/before_manifest.json'
    registration.parent.mkdir(parents=True);registration.write_text(json.dumps(dict(frozen_runtime_source_sha256={})))
    monkeypatch.setattr(launcher,'ROOT',tmp_path)
    paths=launcher.native_snapshot_paths(root)
    assert all(root/'depth_method/rgbd_v4'/n in paths for n in ['policy.py','target.py','localization.py','configuration.py','receiver.py'])


def test_invalid_v4_profile_fails_before_control(config):
    c=copy.deepcopy(config);c['development']['stage2_navigation']['v4']['minimum_gap_m']=0.
    with pytest.raises(ValueError):configuration.validate(c)


@pytest.mark.parametrize('phase,stage,authorized,expected',[
    ('exit',3,True,True),('entry',3,True,False),('exit',2,True,False),('exit',3,False,False)])
def test_receiver_reverse_scope_stays_bound_to_executed_exit(config,phase,stage,authorized,expected):
    packet=dict(command_vw=[-.02,0.],method_revision=REVISION,policy_revision=REVISION,
        epoch='test',observation_time_s=1.,valid_for_s=.2,stage=stage,lidar_used=False,oracle_used=False,
        all_early_brakes_certified=True,v4=dict(phase=phase,exit_authorized=authorized,
        trajectory_id='a'*64,exit_remaining_m=.3))
    assert V4Receiver(config,'test').offer(packet,1.) is expected


def test_arrival_truncates_unexecuted_future_entry_before_exit(policy,monkeypatch):
    import rgbd_v4.policy as m
    from rgbd_v3.trajectory import DockPlan
    policy.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda a,p:np.asarray(p))
    path=np.column_stack((np.linspace(0,.4,101),np.zeros(101),np.zeros(101)))
    policy.dock_plan=DockPlan.make(0,[0,0,0],[0,0,0],path,1,0.)
    policy.confirmation.since=0.;policy.confirmation.sources={1}
    observation=live();observation.update(source_sequence=2,source_time_s=1.)
    monkeypatch.setattr(m,'path_clear',lambda *a,**kw:True)
    assert policy._confirm(SimpleNamespace(time_s=1.),np.array([.2,0.,0.]),True,observation,gap())
    assert policy.terminal and policy.status=='arrived_rgbd_confirmed'
    retained,_=policy.dock_plan.current(policy.odometry)
    assert np.allclose(retained[-1],[.2,0.,0.]) and retained[:,0].max()<=.2+1e-9


def test_waiting_target_view_has_a_bounded_reposition_budget(policy):
    f=SimpleNamespace(time_s=1.);policy.stage=3;policy.phase='entry_turn'
    policy._local_hold(f,np.zeros(3),'missing_range');f.time_s=4.1
    policy._local_hold(f,np.zeros(3),'missing_range')
    assert policy.stage==2 and policy.view_reposition_required and policy.observation_moves==1


def test_empty_surface_fields_can_be_recorded_without_fabricating_geometry(policy,tmp_path):
    from femto_dev.inference import save_map_snapshot
    policy.grid.time=.1;policy.target.fix=dict(center=np.array([1.,0.,.8]),time_s=.1,horizontal_complete=True)
    policy.target.source=dict(anchor=0,pose=np.zeros(3),point=np.array([1.,0.,.8]))
    policy.odometry.source_pose=lambda a,p:np.asarray(p)
    p=tmp_path/'snapshot.npz';save_map_snapshot(policy,p,1)
    with np.load(p) as z:
        assert z['target_surface'].size==0 and z['target_normal'].size==0


def test_dense_candidate_requires_both_disjoint_partitions(monkeypatch,policy):
    import rgbd_v4.localization as m
    from rgbd_v3.localization import MeasuredPivotSLAM as Parent
    def original(s,depth):
        s.depth_motion_diagnostic=dict(qualified_strides=[1],attempts=[]);return None
    monkeypatch.setattr(Parent,'depth_motion_fit',original)
    points=np.array([[i*.01,(i%7)*.03,.8] for i in range(200)]);normals=np.ones_like(points)
    monkeypatch.setattr(m,'sparse_surface_samples',lambda *a:(points,normals))
    calls=[]
    def checked(*args):
        calls.append(1)
        return ((np.eye(2),np.zeros(2),100,.001),dict(accepted=True)) if len(calls)==1 else (None,dict(accepted=False))
    monkeypatch.setattr(m,'checked_fit',checked)
    policy.odometry.depth_reference=np.ones((3,3))
    assert policy.odometry.depth_motion_fit(np.ones((3,3))) is None and len(calls)==2


def test_target_centered_semantics_skips_unused_support_surface_prompts():
    from contextlib import nullcontext
    from femto_dev.semantics import StationSAM
    prompts=[];m=StationSAM.__new__(StationSAM)
    m.config=dict(development=dict(stage2_navigation=dict(target_centered_mode=True)))
    processor=SimpleNamespace(set_image=lambda im:None,set_text_prompt=lambda **kw:prompts.append(kw['prompt']))
    m.model=SimpleNamespace(torch=SimpleNamespace(inference_mode=nullcontext,autocast=lambda *a,**kw:nullcontext(),bfloat16=None),
        processor=processor,_decode=lambda *a:[dict(mask=np.ones((10,10),bool),score=.99)])
    detections,surfaces=m.detect_scene(SimpleNamespace(rgb=np.zeros((10,10,3),np.uint8)),'board')
    assert detections and not surfaces and prompts==['cutting board']


def test_unverified_sink_parts_do_not_become_target_identity(config):
    t,f,m=setup_track(config,np.tile([1.,0.,.8],(100,1)));t.category='sink'
    assert not t.update_native(f,np.zeros(3),[dict(mask=m,score=.99,
        identity_evidence=dict(method='sink_faucet_basin_pair_v1'),identity_part_mask=m)])


def test_independent_gap_evaluator_accepts_oblique_distance_without_plane_normal():
    from evaluation.target_centered import polygon_distance,rectangle
    a=rectangle([0,0],[1,1]);b=rectangle([1.2,0],[2.2,1])
    assert polygon_distance(a,b)==pytest.approx(.2)
    assert polygon_distance(a,rectangle([.5,.5],[1.5,1.5]))==0.
    assert polygon_distance(a,rectangle([1.2,1.2],[2.2,2.2]))==pytest.approx(math.sqrt(.08))


def test_independent_new_score_requires_target_at_image_center(config):
    from evaluation.target_centered import score
    front,_=front_bounds(config)
    target=[[1.,-.05,.85],[1.2,.05,.90]];area=[[[1.,-.5,0.],[1.5,.5,.85]]]
    pose=[1.-front-.2,0.,0.]
    ok=score(pose,'board',target,area,config,'arrived_rgbd_confirmed',[])
    assert ok['success'] and ok['physical_body_to_workarea_gap_m']==pytest.approx(.2)
    bad=score([pose[0],.4,0.],'board',target,area,config,'arrived_rgbd_confirmed',[])
    assert not bad['success'] and not bad['centered']
