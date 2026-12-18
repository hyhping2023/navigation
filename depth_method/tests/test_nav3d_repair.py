"""Behavioral witnesses from the r21 logic audit, plus safety counterexamples."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from femto_dev.stage2_body import LayeredBodyChecker
from femto_dev.stage2_evidence import PersistentEvidenceMap
from femto_dev.stage2_lattice import BodyLatticePlanner
from femto_dev.stage2_views3d import ObservationPlanner,potential_volume_visibility


def config():
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v5.json')
    c['mapping']['extent_m']=4.
    return c


def free_world():
    g=PersistentEvidenceMap(config());g.time=1.;g.free_at[:]=1.;g.revision+=1
    g.current_pose=np.zeros(3)
    return g,LayeredBodyChecker(g)


class ClearFixture:
    grid=SimpleNamespace(revision=1,geometry_epoch=0)
    def motion(self,pose,command,duration,details=False):
        return (True,None) if details else True
    def diagnostic(self,report):return report


def test_r21_wrong_heading_witness_turns_toward_position_under_one_expansion():
    p=BodyLatticePlanner(config())
    pose=np.array([.258,-.964,np.deg2rad(-130.3)])
    goal=np.array([.516,-1.253,np.deg2rad(-157.8)])
    route=p.route(ClearFixture(),pose,goal,max_expansions=1)
    assert route['commands'][0][1]>0
    assert not route['complete'] and route['exit_reason']=='expansion_limit_exhausted'


def test_docking_connector_keeps_its_final_yaw_requirement():
    c=config();c['development']['stage2_navigation']['search']['soft_wall_budget_s']=10.
    route=BodyLatticePlanner(c).route(ClearFixture(),np.zeros(3),np.array([0.,0.,.42]))
    assert route['complete'] and route['requires_goal_yaw']
    assert abs(route['path'][-1][2]-.42)<.08


def test_unproductive_view_cannot_preempt_default_target_observation_route(monkeypatch):
    g,checker=free_world();p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.require_lateral_baseline=True
    p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    goal=np.array([1.,0.,0.]);calls=[]
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='pending_depth_evidence',goal_se2=goal.tolist()),goal.copy()))
    def route(checker,start,target,**kwargs):
        calls.append(kwargs)
        return dict(path=[start.tolist(),[.09,0.,0.]],commands=[[.12,0.]],complete=False,
            progress_m=.09,map_revision=g.revision,blocker=None,requires_goal_yaw=False)
    monkeypatch.setattr(p.body_planner,'route',route)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:(_ for _ in ()).throw(AssertionError('certified task lost to view flag')))
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert calls and not calls[0]['require_yaw'] and command[0]>0
    assert p.stage==2 and not p.action_audit['route_certified']


def test_task_priority_does_not_authorize_unknown_body_sweep(monkeypatch):
    g,checker=free_world();g.free_at[:]=-np.inf;g.revision+=1
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.require_lateral_baseline=True
    assert not p._gate(np.zeros(3),[.06,0.])
    assert not p._gate(np.zeros(3),[0.,.25])


def test_context_only_gain_cannot_authorize_a_recovery_excursion(monkeypatch):
    import femto_dev.stage2_views3d as views
    g,checker=free_world();planner=ObservationPlanner(g.config)
    monkeypatch.setattr(planner,'probes',lambda *a:np.array([[0.,1.,.4]]))
    monkeypatch.setattr(views,'potential_volume_visibility',lambda grid,pose,points:np.array([False]+[True]*(len(points)-1)))
    class Background:
        sources=1;cloud=np.zeros((1,3))
        def __init__(self,*args):pass
        def support(self,pose,points,visible):return visible
        volume_support=support
    monkeypatch.setattr(views,'MeasuredReturnSupport',Background)
    before=g.free_at.copy()
    choice=planner.select(checker,np.zeros(3),np.array([[1.,0.,.4]]),[],lambda *a:True,allow_diagnostic=False)
    assert choice is None and np.array_equal(before,g.free_at)


def test_whole_volume_prediction_rejects_a_center_inside_but_corner_before_min_range():
    g,_=free_world()
    from rgbdnav.contracts import base_from_optical,pose_matrix,transform
    center=transform(np.array([[0.,0.,g.camera['depth_min_m']+.001]]),pose_matrix(np.zeros(3))@base_from_optical(g.camera))
    assert not potential_volume_visibility(g,np.zeros(3),center)[0]


def test_cached_source_geometry_does_not_refresh_its_pose_budget_or_age():
    g=PersistentEvidenceMap(config());g.time=1.;g.pose_budget=0.
    depth=np.full((512,512),2.5,np.float32);depth.setflags(write=False)
    point=np.array([[.00625,.00625,.9875]])
    key=np.column_stack((np.floor((point[:,:2]-g.origin)/(g.resolution/4)),
        np.floor((point[:,2]-g.p['z_min_m'])/(g.z_resolution/2)))).astype(int)
    point=np.column_stack((g.origin+(key[:,:2]+.5)*(g.resolution/4),
        g.p['z_min_m']+(key[:,2]+.5)*(g.z_resolution/2)))
    g.archive=[(.8,0.,8,np.eye(4),depth),(.9,0.,9,np.eye(4),depth)]
    assert g.fine_certified(key,point).all()
    g.fine_free.clear();g.revision+=1
    assert g.fine_certified(key,point).all() and g.source_box_proof_hits>=2
    g.pose_budget=.03;g.revision+=1
    assert not g.fine_certified(key,point).any()
    g.pose_budget=0.;g.time=122.;g.revision+=1
    assert not g.fine_certified(key,point).any()


def test_cached_negative_source_proof_cannot_hide_new_real_depth():
    g=PersistentEvidenceMap(config());g.time=1.;g.pose_budget=0.
    blocked=np.zeros((512,512),np.float32);free=np.full_like(blocked,2.5)
    blocked.setflags(write=False);free.setflags(write=False)
    point=np.array([[.00625,.00625,.9875]])
    key=np.column_stack((np.floor((point[:,:2]-g.origin)/(g.resolution/4)),
        np.floor((point[:,2]-g.p['z_min_m'])/(g.z_resolution/2)))).astype(int)
    point=np.column_stack((g.origin+(key[:,:2]+.5)*(g.resolution/4),
        g.p['z_min_m']+(key[:,2]+.5)*(g.z_resolution/2)))
    g.archive=[(.8,0.,8,np.eye(4),blocked),(.9,0.,9,np.eye(4),blocked)]
    assert not g.fine_certified(key,point).any()
    g.archive += [(1.,0.,10,np.eye(4),free),(1.1,0.,11,np.eye(4),free)]
    g.time=1.1;g.revision+=1
    assert g.fine_certified(key,point).all()
    g._reset_geometry()
    assert not g.source_box_proofs and not g.fine_free


def test_batched_primitive_proofs_preserve_scalar_body_results():
    # Identical partial RGB-D evidence with invalid pixels and actual unknown
    # volume. Prefetch must neither clear it nor create an exemption.
    g1,c1=free_world();g2,c2=free_world()
    for g in [g1,g2]:
        g.free_at[:]=-np.inf
        depth=np.full((512,512),2.5,np.float32);depth[220:240,250:270]=np.nan
        depth.setflags(write=False)
        g.archive=[(.8,0.,8,np.eye(4),depth),(.9,0.,9,np.eye(4),depth)]
        g.revision+=1
    commands=[(.06,0.),(.06,.3),(0.,-.3)]
    before=g2.free_at.copy();c2.prefetch_motions(np.zeros(3),commands,.75)
    for command in commands:
        a,ra=c1.motion(np.zeros(3),command,.75,details=True)
        b,rb=c2.motion(np.zeros(3),command,.75,details=True)
        assert a==b
        if not a:assert ra['reason']==rb['reason'] and ra['time_into_motion_s']==rb['time_into_motion_s']
    assert np.array_equal(before,g2.free_at)


def test_search_resumes_only_on_identical_snapshot_and_geometry(monkeypatch):
    import femto_dev.stage2_lattice as lattice
    class Clock:
        now=0.
        def monotonic(self):self.now+=2.;return self.now
    monkeypatch.setattr(lattice,'time',Clock())
    checker=ClearFixture();checker.grid=SimpleNamespace(revision=1,geometry_epoch=0)
    strict_config=config()
    strict_config['development']['stage2_navigation']['search']['resume_proposals_across_map_updates']=False
    planner=BodyLatticePlanner(strict_config);pose=np.zeros(3);goal=np.array([.9,0.,0.])
    a=planner.route(checker,pose,goal,require_yaw=False)
    b=planner.route(checker,pose,goal,require_yaw=False)
    assert a['expansions']==1 and not a['resumed_same_snapshot']
    assert b['expansions']==2 and b['resumed_same_snapshot']
    checker.grid.revision+=1
    c=planner.route(checker,pose,goal,require_yaw=False)
    assert c['expansions']==1 and not c['resumed_same_snapshot']


def test_vectorized_rectangles_preserve_invalid_pixels_and_strict_depth_boundary():
    from femto_dev.stage2_evidence import SparseRectangleProofCache
    from femto_dev.three_stage import measured_box_proof
    c=config();rng=np.random.default_rng(23)
    points=rng.uniform([-.5,-.5,.26],[.5,.5,2.6],(800,3))
    cache=SparseRectangleProofCache(direct_limit=2048,vectorized_direct=True)
    for sequence in range(3):
        depth=np.full((512,512),2.3,np.float32)
        for bad in [0.,np.nan,np.inf,-1.,c['camera']['depth_max_m']+1]:
            x,y=rng.integers(100,400,size=2);depth[y:y+5,x:x+5]=bad
        expected=measured_box_proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025)
        actual=cache.proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025,sequence)
        assert np.array_equal(expected,actual) and actual.any() and (~actual).any()
    depth=np.full((512,512),2.00000003,np.float64)
    error=c['mapping']['depth_error_constant_m']+c['mapping']['depth_error_quadratic_m']*4.
    points=np.array([[0.,0.,2.-error-.0125+d] for d in [-1e-8,-1e-11,0.,1e-11,1e-8]])
    assert np.array_equal(measured_box_proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025),
        cache.proof(points,np.eye(4),depth,c['camera'],c['mapping'],.0125,.025,4))


def test_short_transit_goal_still_turns_toward_its_position():
    route=BodyLatticePlanner(config()).route(ClearFixture(),np.array([0.,0.,2.]),
        np.array([.13,0.,-2.]),require_yaw=False,max_expansions=1)
    assert route['commands'] and route['commands'][0][1]<0


def test_measured_multikeyframe_refinement_rebases_current_reference_only(monkeypatch):
    from femto_dev.stage2_slam import KeyframeSLAM,relative
    from femto_dev.navigation import NativeAdapter
    from rgbdnav.odometry import Tracking
    import femto_dev.stage2_slam as module
    c=config();c['development']['stage2_navigation']['slam']['local_refinement']={'enabled':True}
    slam=KeyframeSLAM(c,NativeAdapter(c));slam.pose=np.array([.21,.01,.01])
    slam.keyframes=[SimpleNamespace(time_s=0.,odom_pose=np.array([x,0.,0.])) for x in [0.,.1]]
    slam.graph.nodes=[f.odom_pose.copy() for f in slam.keyframes]
    slam.native_reference=(np.zeros((1,3)),None,.9,slam.pose.copy())
    monkeypatch.setattr(slam,'_capture',lambda frame:SimpleNamespace())
    wanted=np.array([.2,0.,0.])
    monkeypatch.setattr(module,'verified_registration',lambda old,current,settings:
        (relative(old.odom_pose,wanted),dict(inliers=80,feature_residual_m=.005)))
    before=[q.copy() for q in slam.graph.nodes]
    result=slam._refine_current_from_keyframes(SimpleNamespace(time_s=1.),Tracking(slam.pose.copy(),True,80,'measured',.005))
    assert np.allclose(result.pose,wanted,atol=1e-5)
    assert np.array_equal(slam.native_reference[3],slam.pose)
    assert all(np.array_equal(a,b) for a,b in zip(before,slam.graph.nodes))
    assert not slam.local_quality['covariance_calibrated']
    assert not slam.local_quality['covariance_authorizes_free_space']


def test_conflicting_keyframes_cannot_move_the_current_pose(monkeypatch):
    from femto_dev.stage2_slam import KeyframeSLAM,relative
    from femto_dev.navigation import NativeAdapter
    from rgbdnav.odometry import Tracking
    import femto_dev.stage2_slam as module
    c=config();c['development']['stage2_navigation']['slam']['local_refinement']={'enabled':True}
    slam=KeyframeSLAM(c,NativeAdapter(c));slam.pose=np.array([.2,0.,0.])
    slam.keyframes=[SimpleNamespace(time_s=0.,odom_pose=np.array([x,0.,0.])) for x in [0.,.1]]
    slam.graph.nodes=[f.odom_pose.copy() for f in slam.keyframes]
    monkeypatch.setattr(slam,'_capture',lambda frame:SimpleNamespace())
    monkeypatch.setattr(module,'verified_registration',lambda old,current,settings:
        (relative(old.odom_pose,np.array([.2+old.odom_pose[0],0.,0.])),dict()))
    before=slam.pose.copy()
    result=slam._refine_current_from_keyframes(SimpleNamespace(time_s=1.),Tracking(before,True,80,'measured',.005))
    assert np.array_equal(result.pose,before)
    assert slam.local_quality['status']=='inconsistent_constraints_rejected'


def test_selective_source_replay_preserves_fusion_clearing_and_original_timestamps():
    slow_config=config();slow_config['development']['stage2_navigation']['evidence']['replay_projection_cache']=False
    fast_config=deepcopy(slow_config)
    fast_config['development']['stage2_navigation']['evidence']['replay_projection_cache']=True
    slow=PersistentEvidenceMap(slow_config);fast=PersistentEvidenceMap(fast_config)
    frames=[]
    for i in range(5):
        depth=np.full((512,512),2. if i==0 else 2.8,np.float32)
        frames.append(SimpleNamespace(time_s=i*.3,sequence=i,depth_m=depth))
    pose=np.zeros(3)
    for frame in frames:
        slow._integrate_measured(frame,pose);fast._integrate_measured(frame,pose)
    for field in ['free_at','occupied','seen','source_budget','source_sequence','clear_count','clear_last']:
        assert np.array_equal(getattr(slow,field),getattr(fast,field)),field
    slow._reset_geometry();fast._reset_geometry()
    # Different array ownership, same original measured source. A moved
    # source must be reprojected; the unchanged sources may reuse projections.
    for i,frame in enumerate(frames):
        q=np.array([.1,0.,0.]) if i==2 else pose
        reopened=SimpleNamespace(time_s=frame.time_s,sequence=frame.sequence,depth_m=frame.depth_m.copy())
        slow._integrate_measured(reopened,q);fast._integrate_measured(reopened,q)
    assert fast.projected_source_hits==4 and fast.projected_source_misses==6
    for field in ['free_at','occupied','seen','source_budget','source_sequence','clear_count','clear_last']:
        assert np.array_equal(getattr(slow,field),getattr(fast,field)),field
    assert slow.pose_budget==fast.pose_budget and fast.time==frames[-1].time_s


def test_persistent_observation_tasks_follow_graph_coordinates_without_free_authority():
    from femto_dev.stage2_tasks import ObservationTasks
    g,_=free_world();tasks=ObservationTasks({})
    slam=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:q)
    goal=np.array([.6,0.,0.]);before=g.free_at.copy()
    identifier=tasks.register(slam,goal,g);tasks.reached(identifier)
    slam.source_pose=lambda anchor,q:q+np.array([.2,.1,0.])
    same=tasks.register(slam,goal+np.array([.2,.1,0.]),g)
    assert same==identifier and len(tasks.nodes)==1 and tasks.nodes[0]['visits']==1
    assert not tasks.nodes[0]['prediction_authorizes_motion']
    assert np.array_equal(before,g.free_at)


def test_joint_goal_selection_can_find_an_alternative_connected_endpoint():
    from femto_dev.stage2_docking3d import DockingCandidates
    c=config();selector=DockingCandidates(c)
    first=dict(status='certified_endpoint',goal_se2=[1.,0.,0.],standoff_m=.12,tangent_offset_m=0.)
    second=dict(first,goal_se2=[1.,.04,0.],tangent_offset_m=.04)
    selector.last=[first,second];tracker=SimpleNamespace(fix={'normal':np.array([-1.,0.])})
    class Planner:
        def route(self,checker,pose,target,**kwargs):
            return dict(complete=target[1]>.02,progress_m=0.,commands=[[.12,0.]],map_revision=1)
    chosen,goal,records=selector.select_connected(tracker,None,np.zeros(3),Planner(),first,np.array(first['goal_se2']))
    assert chosen is second and tracker.selected_parameters==(.12,.04)
    assert len(records)==2 and records[1]['complete']


def test_complete_transit_xy_path_is_not_a_complete_docking_connector(monkeypatch):
    g,checker=free_world();p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    goal=np.array([1.,0.,.4]);p.target=SimpleNamespace(complete_anchor=True,fix=dict(time_s=1.,normal=np.array([-1.,0.])))
    monkeypatch.setattr(p.docking_candidates,'assess',lambda *a:(dict(status='certified_endpoint',goal_se2=goal.tolist()),goal.copy()))
    monkeypatch.setattr(p.body_planner,'route',lambda *a,**k:dict(path=[[0.,0.,0.],goal.tolist()],
        commands=[[.12,0.]],complete=True,progress_m=1.,map_revision=g.revision,blocker=None,requires_goal_yaw=False))
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert command[0]>0 and p.stage==2
    assert p.action_audit['planning_goal_route_certified'] and not p.action_audit['route_certified']


def test_control_clock_expires_even_when_producer_does_not_return():
    from femto_dev.stage2_execution import ControlMailbox
    now=[10.];box=ControlMailbox('task',.2,clock=lambda:now[0]);box.update_world_version(1,5)
    packet=dict(epoch='task',clock_id='local_monotonic',observation_sequence=1,geometry_epoch=1,map_revision=5,
        observation_wall_monotonic_s=9.95,decision_wall_monotonic_s=9.99,valid_for_s=.2,
        command_vw=[.06,0.],all_early_brakes_certified=True)
    assert box.offer(packet) and box.command()[0]>.0
    now[0]=10.16
    assert not box.command().any()
    assert not box.offer(dict(packet,observation_sequence=2))


def test_control_bridge_rejects_old_map_epochs_and_out_of_order_results():
    from femto_dev.stage2_execution import ControlMailbox
    box=ControlMailbox('task',.2,clock=lambda:10.);box.update_world_version(1,5)
    packet=dict(epoch='task',clock_id='local_monotonic',observation_sequence=2,geometry_epoch=1,map_revision=5,
        observation_wall_monotonic_s=9.95,decision_wall_monotonic_s=9.99,valid_for_s=.2,
        command_vw=[.06,0.],all_early_brakes_certified=True)
    assert box.offer(packet)
    assert not box.offer(dict(packet,observation_sequence=1))
    assert not box.offer(dict(packet,observation_sequence=3,epoch='previous_task'))
    box.update_world_version(2,6)
    assert not box.command().any() and not box.offer(dict(packet,observation_sequence=3))


def test_queued_native_slots_attempt_each_case_once_without_gpu_overlap():
    import importlib.util
    import threading
    path=Path(__file__).resolve().parents[1]/'scripts/run_nav3d_development.py'
    spec=importlib.util.spec_from_file_location('repair_scheduler',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    lock=threading.Lock();active=set();attempts=[];barrier=threading.Barrier(2)
    def worker(item):
        name,gpu=item
        with lock:
            assert gpu not in active;active.add(gpu);attempts.append(name)
            first=len(attempts)<=2
        if first:barrier.wait(timeout=3.)
        with lock:active.remove(gpu)
        return dict(case=name,outcome='complete')
    names=['a','b','c','d','e']
    events=module.run_case_queue(names,[0,1],worker)
    assert sorted(attempts)==names and len(events)==len(names) and not active


def test_wall_guard_accepts_a_fresh_stop_without_claiming_new_braking_proof():
    from femto_dev.stage2_execution import ControlMailbox
    box=ControlMailbox('task',.2,clock=lambda:10.);box.update_world_version(1,5)
    packet=dict(epoch='task',clock_id='local_monotonic',observation_sequence=2,geometry_epoch=1,map_revision=5,
        observation_wall_monotonic_s=9.95,decision_wall_monotonic_s=9.99,valid_for_s=.2,
        command_vw=[0.,0.],all_early_brakes_certified=False)
    assert box.offer(packet) and not box.command().any()


def test_adaptive_observation_standoff_selects_a_closer_certified_body_pose(monkeypatch):
    p=Nav3DPolicy(config(),'board')
    p.settings['adaptive_observation_approach']={'enabled':True,'offsets_m':[.1,.2,.32,.48]}
    p.target=SimpleNamespace(fix={'normal':np.array([-1.,0.])})
    goal=np.array([1.,0.,0.])
    monkeypatch.setattr(p.checker,'assess',lambda q:dict(valid=abs(q[0]-.8)<1e-6,reason='measured'))
    selected=p._observation_approach_goal(np.zeros(3),goal)
    assert np.allclose(selected,[.8,0.,0.]) and p.observation_approach_offset==.2
    monkeypatch.setattr(p.checker,'assess',lambda q:dict(valid=False,reason='unknown'))
    assert np.array_equal(selected,p._observation_approach_goal(np.zeros(3),goal))
    assert all(not d['docking_endpoint_certified'] for d in p.observation_approach_diagnostics)


def test_joint_registration_keeps_texture_constraints_in_a_weak_depth_direction():
    from femto_dev.stage2_registration import fit_joint_rgbd
    rng=np.random.default_rng(24)
    features=rng.uniform([-.7,-.7,.2],[.7,.7,1.],(100,3));targets=features.copy();targets[:,:2]+=[.01,-.005]
    cloud=rng.uniform([-.8,-.8,.2],[.8,.8,1.],(500,3));cloud[:,0]=.8
    target_cloud=cloud.copy();target_cloud[:,:2]+=[.01,-.005];normals=np.tile([1.,0.,0.],(len(cloud),1))
    fit=fit_joint_rgbd(features,targets,cloud,target_cloud,normals,(np.eye(2),np.array([.01,-.005]),100,0.))
    assert fit is not None and np.allclose(fit[1],[.01,-.005],atol=1e-6)


def test_motion_cannot_spend_the_last_source_budget_and_lose_its_stop_evidence():
    g,checker=free_world();g.time=4.;g.free_at[:]=0.;g.seen[:]=2;g.source_budget[:]=0.
    g.pose_budget=.0249;g.current_pose=np.array([-1.5,-1.5,0.]);g.revision+=1
    g.evidence['qualify_motion_horizon']=True
    assert checker.assess(np.zeros(3))['valid']
    valid,report=checker.motion(np.zeros(3),[.12,0.],.4,details=True)
    assert not valid and report['evidence_evaluated_budget_m']>.025
    assert checker.assess(np.zeros(3))['valid']
    assert g.time==4. and g.pose_budget==.0249


def test_future_fine_rejection_cannot_poison_a_current_measured_proof():
    g=PersistentEvidenceMap(config());g.time=1.;g.pose_budget=.0249
    depth=np.full((512,512),2.5,np.float32);depth.setflags(write=False)
    key=np.array([[160,160,37]])
    point=np.column_stack((g.origin+(key[:,:2]+.5)*(g.resolution/4),
        g.p['z_min_m']+(key[:,2]+.5)*(g.z_resolution/2)))
    g.archive=[(.8,0.,8,np.eye(4),depth),(.9,0.,9,np.eye(4),depth)]
    assert not g.fine_certified(key,point,evaluation_time_s=1.4,evaluation_budget_m=.0251).any()
    assert g.fine_certified(key,point).all()


def test_horizon_bound_covers_each_native_early_stop():
    from femto_dev.stage2_horizon import lease_horizon
    from rgbnav.motion_lease import discrete_motion_commands
    c=config()['execution'];dt=1./c['control_hz'];previous=[.12,.4];requested=[.03,-.3]
    horizon,bound=lease_horizon(c,previous,requested)
    sequence=discrete_motion_commands(c,previous,requested,c['command_lease_s']+dt)
    for k in range(8):
        tail=discrete_motion_commands(c,previous if k==0 else sequence[k-1],[0.,0.],0.)
        actual=np.concatenate((sequence[:k],tail))
        assert len(actual)*dt<=horizon+1e-12
        assert ((abs(actual[:,0])*.01+abs(actual[:,1])*.001).sum()*dt)<=bound+1e-12


def test_frontier_hypothesis_does_not_rotate_with_the_camera_heading():
    g,checker=free_world();p=Nav3DPolicy(g.config,'board');p.grid,p.checker=g,checker
    first=p._exploration_goals(np.zeros(3))[0]
    second=p._exploration_goals(np.array([0.,0.,.8]))[0]
    assert np.array_equal(first,second) and p.exploration_departure['hypothesis_only']
    assert p.exploration_departure['motion_authority']=='current_route_edges_and_native_lease_only'


def test_new_task_resets_observation_offset_but_keeps_spatial_tasks():
    p=Nav3DPolicy(config(),'board');p.observation_approach_offset=.1
    p.observation_tasks.nodes=[{'id':1}]
    p._reset_navigation()
    assert p.observation_approach_offset is None and p.observation_tasks.nodes==[{'id':1}]


def test_target_extent_center_is_not_pulled_by_perspective_sample_density():
    from femto_dev.stage2_targets import observed_extent_center
    xx,yy=np.meshgrid(np.linspace(.2,.4,21),np.linspace(-.2,.2,41))
    balanced=np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size,.8)))
    near=balanced[balanced[:,1]<0]
    sampled=np.concatenate((balanced,np.tile(near,(20,1))))
    median=np.median(sampled,axis=0);before=sampled.copy()
    center,info=observed_extent_center(sampled,np.array([1.,0.]),median,{'voxel_m':.01})
    assert median[1]<-.08 and abs(center[1])<.01
    assert info['method']=='spatially_balanced_observed_extent' and not info['free_space_authority']
    assert np.array_equal(before,sampled)


def test_partial_semantic_refresh_keeps_the_original_geometry_anchor(monkeypatch):
    from femto_dev.stage2_docking3d import AnchoredSurfaceTracker
    from femto_dev.stage2_targets import FiniteSurfaceTracker
    slam=SimpleNamespace(anchor_id=1,source_pose=lambda anchor,q:q+np.array([.4,0.,0.]))
    t=AnchoredSurfaceTracker(config(),'board',None,slam)
    original=dict(sequence=1,time_s=1.,center=np.array([1.,1.,.8]),surface=np.array([.8,1.,.8]),
        normal=np.array([-1.,0.]),finite_edge_tangent_interval_m=[-1.5,-.5],geometry_reused=False)
    t.fix=deepcopy(original);t.source_fix=deepcopy(original);t.source_anchor=0;t.source_pose=np.zeros(3)
    t.source_endpoints=np.array([[.8,.5,.8],[.8,1.5,.8]])
    updated=dict(original,sequence=3,time_s=3.,center=np.array([1.2,1.,.8]),geometry_reused=True)
    monkeypatch.setattr(FiniteSurfaceTracker,'update_native',lambda self,*args:setattr(self,'fix',deepcopy(updated)))
    t.update_native(SimpleNamespace(sequence=3),np.array([.8,0.,0.]),[])
    assert t.source_anchor==0 and np.array_equal(t.source_pose,np.zeros(3))
    t.reanchor()
    assert np.allclose(t.fix['center'],[1.4,1.,.8]) and t.fix['sequence']==3 and t.fix['time_s']==3.


def test_table_context_is_inferred_even_without_a_board_detection():
    from contextlib import nullcontext
    from femto_dev.semantics import StationSAM
    prompts=[]
    class Processor:
        def set_image(self,image):return 0
        def set_text_prompt(self,state,prompt):prompts.append(prompt);return prompt
    fake=SimpleNamespace(torch=SimpleNamespace(inference_mode=nullcontext,
        autocast=lambda *a,**k:nullcontext(),bfloat16='mock'),processor=Processor(),
        _decode=lambda value,shape:[dict(mask=np.ones(shape,bool),score=.9)] if value=='table' else [])
    model=StationSAM.__new__(StationSAM);model.model=fake;frame=SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8))
    assert model.detect(frame,'board')==[] and prompts==['cutting board']
    prompts.clear();targets,surfaces=model.detect_scene(frame,'board')
    assert targets==[] and len(surfaces)==1 and prompts==['cutting board','table']


def test_context_only_transport_does_not_fabricate_target_detections(tmp_path):
    from femto_dev.inference import FileSemanticDetector
    np.savez_compressed(tmp_path/'000001.response.npz',masks=np.empty((0,8,8),bool),scores=[],
        surface_masks=np.ones((1,8,8),bool),surface_scores=[.9])
    detector=FileSemanticDetector(tmp_path)
    assert detector.detect(SimpleNamespace(sequence=1,time_s=1.,rgb=np.zeros((8,8,3),np.uint8)),'board')==[]
    assert len(detector.last_surfaces)==1 and detector.last['targets']==0 and detector.last['surfaces']==1


def test_support_semantics_cannot_authorize_an_unobserved_rotation(monkeypatch):
    g,checker=free_world();g.free_at[:]=-np.inf;g.revision+=1
    p=Nav3DPolicy(g.config,'board');p.stage=2;p.grid,p.checker=g,checker
    p.settings['semantic_search']={'enabled':True}
    p.semantic_search_memory.settings=p.settings['semantic_search']
    p.semantic_search_memory.instances=[dict(id=0,inspections=0,anchor_id=0,source_pose=[0.,0.,0.],
        center=[.7,0.,.8],time_s=1.,score=.9,cropped_left=False,cropped_right=True)]
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:np.zeros(2))
    command=p._travel(SimpleNamespace(time_s=1.,sequence=1),np.zeros(3),True)
    assert not command.any() and p.target.fix is None and p.view_count==1


def test_connected_docking_candidates_keep_the_nominal_close_standoff_preference():
    from femto_dev.stage2_docking3d import DockingCandidates
    selector=DockingCandidates(config())
    close=dict(status='certified_endpoint',goal_se2=[1.,0.,0.],standoff_m=.12,tangent_offset_m=0.)
    far=dict(close,goal_se2=[.95,0.,0.],standoff_m=.17)
    selector.last=[close,far];tracker=SimpleNamespace(fix={'normal':np.array([-1.,0.])})
    class Planner:
        def route(self,checker,pose,target,**kwargs):
            return dict(complete=True,progress_m=1.,commands=[[.12,0.]]*(3 if target[0]==1. else 1),map_revision=1)
    chosen,_,_=selector.select_connected(tracker,None,np.zeros(3),Planner(),far,np.array(far['goal_se2']))
    assert chosen is close


def test_exact_pose_cache_cannot_reuse_a_free_pose_across_an_obstacle_boundary():
    g,checker=free_world();g.config['development']['stage2_navigation']['search']['exact_pose_cache']=True
    g.current_pose=np.array([-1.5,-1.5,0.])
    cell=g.cells(np.array([.025,.025]));z=np.argmin(abs(g.z-.15));g.occupied[cell[0],cell[1],z]=True;g.revision+=1
    assert checker.assess(np.array([-.3175002,0.,0.]))['valid']
    assert not checker.assess(np.array([-.3174998,0.,0.]))['valid']


def test_new_geometric_target_gets_a_stopped_confirmation_before_more_context_search():
    p=Nav3DPolicy(config(),'board');p.settings['semantic_search']={'enabled':True}
    p.target.fix={'time_s':1.};p.target.complete_anchor=False
    guidance=p._semantic_search_guidance(SimpleNamespace(time_s=1.2,sequence=12),np.zeros(3),True)
    assert guidance['hold'] and p.view_count==0


def test_new_certified_nominal_endpoint_replaces_a_retained_offset():
    from femto_dev.stage2_docking3d import DockingCandidates
    selector=DockingCandidates(config())
    tracker=SimpleNamespace(fix=dict(normal=np.array([1.,0.]),surface=np.array([0.,0.,.8]),
        finite_edge_tangent_interval_m=[-1.,1.],finite_surface_validated=True,sequence=1,time_s=1.),
        selected_parameters=(.17,.075),candidate_pose=lambda s,o:np.array([.3+s,o,0.]))
    checker=SimpleNamespace(grid=SimpleNamespace(revision=1),
        assess=lambda *a,**k:dict(valid=True,reason='certified',occupied_xyz=[]),
        diagnostic=lambda report:{})
    chosen,_=selector.assess(tracker,checker,np.zeros(3))
    assert chosen['tangent_offset_m']==0. and chosen['standoff_m']==.12


def test_unstable_fresh_candidates_cannot_renew_confirmation_hold_forever():
    p=Nav3DPolicy(config(),'board');p.settings['semantic_search']={'enabled':True}
    p.target.fix={'time_s':1.};p.target.complete_anchor=False
    assert p._semantic_search_guidance(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),True)['hold']
    p.target.fix['time_s']=3.
    assert p._semantic_search_guidance(SimpleNamespace(time_s=3.,sequence=30),np.zeros(3),True) is None


def test_support_departure_faces_its_position_before_leaving_the_start(monkeypatch):
    p=Nav3DPolicy(config(),'board');p.stage=2
    p.semantic_search_memory.instances=[dict(id=0,inspections=0,anchor_id=0,source_pose=[0.,0.,0.],
        center=[1.,-2.,.8],time_s=1.,score=.9,cropped_left=False,cropped_right=False)]
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:q.copy())
    monkeypatch.setattr(p,'_support_departure_length',lambda *args:.6)
    guidance=p._semantic_search_guidance(SimpleNamespace(time_s=1.,sequence=1),np.zeros(3),True)
    assert guidance['role']=='semantic_support_advance_heading'
    assert np.array_equal(guidance['goal'][:2],np.zeros(2)) and guidance['goal'][2]<-.8
    goal=np.asarray(p.semantic_search_state['goal'])
    pose=np.array([0.,0.,guidance['goal'][2]])
    after=p._semantic_search_guidance(SimpleNamespace(time_s=2.,sequence=2),pose,True)
    assert after['role']=='semantic_support_approach' and np.allclose(after['goal'],goal)
    assert p.view_count==1 and p.view_total_s==1.


def test_stalled_support_advance_releases_the_task_without_claiming_an_inspection(monkeypatch):
    p=Nav3DPolicy(config(),'board');p.stage=2
    p.semantic_search_memory.instances=[dict(id=0,inspections=0,anchor_id=0,source_pose=[0.,0.,0.],
        center=[2.,0.,.8],time_s=1.,score=.9,cropped_left=False,cropped_right=False,target_confirmed=False)]
    p.odometry=SimpleNamespace(anchor_id=0,source_pose=lambda anchor,q:q.copy())
    monkeypatch.setattr(p,'_support_departure_length',lambda *args:.6)
    p._semantic_search_guidance(SimpleNamespace(time_s=1.,sequence=1),np.zeros(3),True)
    effect=p._semantic_search_guidance(SimpleNamespace(time_s=7.,sequence=7),np.zeros(3),True)
    hint=p.semantic_search_memory.instances[0]
    assert effect['hold'] and p.semantic_search_state is None
    assert hint['failed_approaches']==1 and hint['inspections']==0 and not hint['target_confirmed']


def test_pending_docking_endpoint_uses_a_separate_far_entry_before_alignment():
    p=Nav3DPolicy(config(),'board');goal=np.array([1.,0.,0.])
    entry,prepared=p._target_approach_goal(np.array([0.,.3,.5]),goal)
    assert not prepared and np.allclose(entry,[.6,0.,0.])
    assert p.settings['approach_pending_endpoint_with_certified_prefix']
    assert not p.approach_corridor_diagnostics['motion_authority']


def test_support_heading_checks_the_whole_turn_before_its_first_command(monkeypatch):
    p=Nav3DPolicy(config(),'board');p.stage=2
    goal=np.array([0.,0.,-1.])
    monkeypatch.setattr(p,'_semantic_search_guidance',lambda *a:dict(goal=goal,role='semantic_support_advance_heading'))
    monkeypatch.setattr(p,'_localization_view_model',lambda:None)
    checked=[]
    def motion(pose,command,duration,**kwargs):
        checked.append(duration);return duration<=.4
    monkeypatch.setattr(p.checker,'motion',motion)
    monkeypatch.setattr(p,'_begin_observation',lambda *a,**k:np.zeros(2))
    assert not p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True).any()
    assert checked and checked[0]==4.
