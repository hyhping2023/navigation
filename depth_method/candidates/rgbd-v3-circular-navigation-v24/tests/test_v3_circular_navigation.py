"""Behavioural v3 regressions: geometry, following, task continuity and leases."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import pytest
from rgbd_v3 import REVISION
from rgbd_v3 import configuration
from rgbd_v3.geometry import CircleMap,rotation_radius
from rgbd_v3.trajectory import DockPlan,PathFollower,entry_curve,path_clear,express,transit_command
from rgbd_v3.receiver import V3Receiver
from rgbd_v3.semantic_map import SemanticAtlas
from rgbd_v3.policy import CircularNavigationPolicy
from rgbd_v2.semantic_async import AsyncSemantics,SemanticSource
from femto_dev.stage2_nav3d import load_nav3d
from rgbdnav.planning import advance,wrap


@pytest.fixture
def config(monkeypatch):
    import sys
    from femto_dev.synchronous_execution import REMOVED_MODULES
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(Path(configuration.__file__).parents[1]/'config/femto_depth_v3_circular_navigation_v24.json')


@pytest.fixture
def policy(config):
    p=CircularNavigationPolicy(config,'board')
    p.grid.time=.1;p.grid.free_at.fill(.1);p.grid.occupied.fill(False)
    p.grid.current_pose=np.zeros(3);p.grid.revision+=1
    p.stage=2;p.phase='transit'
    return p


def field(size=100,radius=.44):
    return CircleMap(np.ones((size,size),bool),np.zeros((size,size),bool),[-2.5,-2.5],.05,radius)


def test_actual_offset_radius_encloses_all_padded_corners(config):
    b=np.asarray(config['development']['stage2_navigation']['depth_v2']['full_height_map']['body_bounds_m'])
    r=rotation_radius(b,.04)
    assert r==pytest.approx(.43777456082417926)
    assert r>np.linalg.norm((b[1,:2]-b[0,:2])/2+.04)
    for x in (b[0,0]-.04,b[1,0]+.04):
        for y in (b[0,1]-.04,b[1,1]+.04):assert math.hypot(x,y)<=r+1e-12


@pytest.mark.parametrize('radius',[0.,-1.,float('nan'),float('inf')])
def test_invalid_circle_geometry_is_rejected(radius):
    with pytest.raises(ValueError):field(radius=radius)


def test_unknown_cell_and_map_edge_are_not_free():
    known=np.ones((100,100),bool);known[50,50]=False
    c=CircleMap(known,np.zeros_like(known),[-2.5,-2.5],.05,.44)
    assert not c.clear([0.,0.]) and not c.clear([-2.1,0.])
    assert c.clear([1.,0.])


def test_fixed_start_certificate_never_moves_or_overrides_hit():
    known=np.zeros((100,100),bool);hit=known.copy()
    c=CircleMap(known,hit,[-2.5,-2.5],.05,.4,([0,0],.5))
    assert c.clear([0.,0.]) and not c.clear([.3,0.])
    hit[50,50]=True
    assert not CircleMap(known,hit,[-2.5,-2.5],.05,.4,([0,0],.5)).clear([0.,0.])


@pytest.mark.parametrize('width,passable',[(.7,False),(1.2,True)])
def test_corridor_requires_rotation_space(width,passable):
    known=np.ones((100,100),bool);occupied=np.ones_like(known)
    half=int(width/.05/2);occupied[:,50-half:50+half]=False
    c=CircleMap(known,occupied,[-2.5,-2.5],.05,.44)
    assert (c.plan([-1.5,0],[1.5,0]) is not None)==passable


def test_route_goes_around_obstacle_and_every_segment_is_clear():
    c=field();occupied=c.blocked.copy();occupied[44:56,43:57]=True
    c=CircleMap(np.ones_like(occupied),occupied,c.origin,.05,.3)
    route=c.plan([-1.5,0],[1.5,0])
    assert route is not None and len(route)>2
    assert all(c.segment(a,b) for a,b in zip(route[:-1],route[1:]))
    assert not c.segment([-1.5,0],[1.5,0])


def test_plan_does_not_snap_blocked_endpoint_to_free_cell():
    c=field();c.blocked[50,50]=True
    assert c.plan([-1.,0],[0.,0]) is None


def test_transit_forward_and_turn_commands_do_not_reverse():
    route=np.array([[0,0],[1,0]])
    v,done=transit_command([0,0,0],route)
    assert v[0]>.12 and not done
    v,done=transit_command([0,0,math.pi/2],route)
    assert v[0]==0 and v[1]<0


def test_committed_curve_forward_then_reverse_returns_to_staging():
    curve=entry_curve([0,0,0],[.35,.025,0])
    assert curve is not None
    pose=curve[0].copy()
    for reverse in (False,True):
        follower=PathFollower(curve[::-1] if reverse else curve,reverse=reverse)
        for _ in range(3000):
            command,done=follower.command(pose,.03)
            assert command[0]<=0 if reverse else command[0]>=0
            if done:break
            pose=advance(pose,command,.1)
        assert done,follower.last
    assert np.linalg.norm(pose[:2]-curve[0,:2])<.015
    assert abs(wrap(pose[2]-curve[0,2]))<.03


def test_forward_entry_rejects_rear_goal_or_cusp():
    assert entry_curve([0,0,0],[-.3,0,0]) is None
    assert entry_curve([0,0,math.pi],[.3,0,0]) is None


def test_follower_stops_on_large_tracking_deviation():
    f=PathFollower(entry_curve([0,0,0],[.3,0,0]))
    command,done=f.command([.1,.1,0],.03)
    assert not command.any() and not done and f.last['reason']=='trajectory_deviation'


def test_graph_correction_moves_both_path_and_staging_without_changing_identifier():
    poses=entry_curve([0,0,0],[.3,0,0])
    p=DockPlan.make(0,[0,0,0],[0,0,0],poses,7,1.)
    slam=SimpleNamespace(source_pose=lambda anchor,pose:np.array([1.,2.,math.pi/2]))
    corrected,staging=p.current(slam)
    assert np.allclose(corrected[-1,:2],[1.,2.3]) and np.allclose(staging[:2],[1.,2.])
    assert len(p.identifier)==64 and np.array_equal(p.poses,poses)


def packet(config,epoch,command=(-.02,0.),phase='exit',stage=3):
    return dict(command_vw=list(command),method_revision=REVISION,policy_revision=REVISION,
        epoch=epoch,observation_time_s=1.,valid_for_s=.2,stage=stage,lidar_used=False,oracle_used=False,
        all_early_brakes_certified=True,v3=dict(phase=phase,exit_authorized=True,
        trajectory_id='a'*64,exit_remaining_m=.3))


def test_receiver_accepts_scoped_reverse_then_expires(config):
    r=V3Receiver(config,'test');p=packet(config,'test')
    assert r.offer(p,1.) and r.lease.command(1.1)[0]<0
    assert not r.lease.command(1.21).any()


@pytest.mark.parametrize('mutation',[
    lambda p:p.update(stage=2),lambda p:p['v3'].update(phase='entry'),
    lambda p:p['v3'].update(exit_authorized=False),lambda p:p['v3'].update(trajectory_id=None),
    lambda p:p['v3'].update(exit_remaining_m=.9),lambda p:p.update(command_vw=[-.04,0]),
    lambda p:p.update(all_early_brakes_certified=False),lambda p:p.update(epoch='old'),
    lambda p:p.update(oracle_used=True),lambda p:p.update(command_vw=[float('nan'),0]),
])
def test_receiver_rejects_unscoped_or_invalid_reverse(config,mutation):
    r=V3Receiver(config,'test');p=packet(config,'test');mutation(p)
    assert not r.offer(p,1.)


def test_receiver_rejects_duplicate_or_late_source(config):
    r=V3Receiver(config,'test');p=packet(config,'test')
    assert r.offer(p,1.) and not r.offer(p,1.1)
    assert not V3Receiver(config,'test').offer(p,1.3)


def test_current_obstacle_blocks_entry_and_reverse_lease(policy):
    curve=entry_curve([0,0,0],[.3,0,0])
    assert path_clear(policy.checker,curve)
    ij=policy.grid.cells(np.array([[.4,0]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.revision+=1
    assert not path_clear(policy.checker,curve)


def test_reverse_lease_is_geometrically_certified(policy):
    policy.stage=3;policy.phase='exit';policy.pending_category='sink'
    policy.dock_plan=DockPlan.make(0,[0,0,0],[0,0,0],entry_curve([0,0,0],[.3,0,0]),1,0.)
    policy.follower=PathFollower(policy.dock_plan.poses[::-1],reverse=True)
    assert policy._lease_safe(np.array([.3,0,0]),np.zeros(2),np.array([-.03,0]))
    policy.phase='entry'
    assert not policy._lease_safe(np.array([.3,0,0]),np.zeros(2),np.array([-.03,0]))


def test_semantic_rotation_coverage_uses_actual_source_views(config):
    atlas=SemanticAtlas(config['camera'])
    slam=SimpleNamespace(source_pose=lambda a,p:p)
    for i,yaw in enumerate(np.linspace(-math.pi,math.pi,24,endpoint=False)):
        source=SemanticSource(SimpleNamespace(sequence=i,time_s=float(i)),0,(0,0,yaw),'board','epoch')
        assert atlas.observe(source,{'board':[.2,.3,.4]})
    assert atlas.coverage(slam,'board').all()
    assert not atlas.coverage(slam,'sink').any()


def test_semantic_map_does_not_change_free_or_occupied(config):
    atlas=SemanticAtlas(config['camera']);c=field();before=c.blocked.copy()
    source=SemanticSource(SimpleNamespace(sequence=0,time_s=0.),0,(0,0,0),'board','epoch')
    atlas.observe(source,{'board':[.2,.3,.4]})
    ranked=atlas.rank([[1.,0],[-1.,0]],[0,0,0],'board',SimpleNamespace(source_pose=lambda a,p:p),1.,c)
    assert len(ranked)==2 and np.array_equal(before,c.blocked)


def test_semantic_duplicate_and_invalid_scores_not_accepted(config):
    atlas=SemanticAtlas(config['camera'])
    source=SemanticSource(SimpleNamespace(sequence=1,time_s=0.),0,(0,0,0),'board','epoch')
    with pytest.raises(ValueError):atlas.observe(source,{'board':[float('nan'),0,0]})
    assert atlas.observe(source,{'board':[.1,.2,.3]})
    assert not atlas.observe(source,{'board':[.9,.9,.9]})


def test_async_result_keeps_original_frame_and_relevance():
    class Detector:
        last_surfaces=[];last_identity_landmarks=[]
        last_relevance_scores={'board':[.1,.2,.3]}
        def detect(self,frame,category):return [dict(original_sequence=frame.sequence)]
    worker=AsyncSemantics(Detector())
    source=SemanticSource(SimpleNamespace(sequence=9),3,(1,2,.4),'board','epoch')
    worker.submit(source)
    result=[];deadline=time.monotonic()+2
    while not result and time.monotonic()<deadline:
        result=worker.poll();time.sleep(.001)
    assert result and result[0]['source'] is source
    assert result[0]['detections'][0]['original_sequence']==9
    assert result[0]['relevance_scores']['board']==[.1,.2,.3]
    assert worker.close()


def test_v3_rejects_global_reverse_and_changed_map_rule(config):
    bad=copy.deepcopy(config);bad['development']['stage2_navigation']['reverse_allowed']=True
    with pytest.raises(ValueError):configuration.validate(bad)
    bad=copy.deepcopy(config);bad['development']['stage2_navigation']['depth_v2']['full_height_map']['free_rule']='unknown_is_free'
    with pytest.raises(ValueError):configuration.validate(bad)


def test_candidate_constructor_uses_new_planner_and_original_map(policy):
    assert policy.radius==pytest.approx(.43777456082417926)
    assert policy.grid.ray_rule and policy.checker.mode=='full_height_single_map'
    assert type(policy).__name__=='CircularNavigationPolicy'
    assert policy.settings['reverse_allowed'] is False


def test_source_task_switch_retains_entry_and_changes_epoch_once(policy):
    policy.odometry.source_pose=lambda anchor,pose:np.asarray(pose)
    curve=entry_curve([0,0,0],[.3,0,0])
    policy.dock_plan=DockPlan.make(0,[0,0,0],[0,0,0],curve,1,0.)
    old_epoch=policy.epoch;old_grid=policy.grid;old_slam=policy.odometry
    policy.stage=3;policy.phase='docked';policy.terminal=True;policy.status='arrived_rgbd_confirmed'
    policy.set_goal('sink')
    assert policy.phase=='exit' and policy.stage==3 and policy.category=='sink'
    assert policy.epoch!=old_epoch and policy.leg==1 and policy.grid is old_grid and policy.odometry is old_slam
    epoch=policy.epoch
    receiver=V3Receiver(policy.config,epoch)
    assert receiver.offer(packet(policy.config,epoch),1.)
    policy._complete_exit()
    assert policy.stage==2 and policy.phase=='transit' and policy.epoch==epoch and policy.leg==1


def test_switch_before_arrival_is_rejected(policy):
    with pytest.raises(ValueError):policy.set_goal('sink')


def test_circle_lease_checks_every_early_brake_before_transit(policy):
    from rgbd_v3.motion import circle_lease_safe
    class Circle:
        def __init__(self):self.visited=[]
        def clear(self,q,extra=0.):
            self.visited.append(np.asarray(q).copy())
            return q[0]<.015
    circle=Circle()
    assert not circle_lease_safe(policy.checker,circle,[0,0,0],[.15,0],[.15,.1])
    assert len(circle.visited)>1


def test_staging_selection_obeys_strict_goal_and_never_requests_dock_rotation(policy):
    policy.odometry.source_pose=lambda a,p:np.asarray(p)
    goal=np.array([.6,0,0])
    policy.target=SimpleNamespace(fix=dict(sequence=10,time_s=.1),complete_anchor=True,
        candidate_pose=lambda distance,offset:goal.copy())
    assert policy._select_dock(SimpleNamespace(time_s=.1),np.array([-.3,0,0]))
    curve,staging=policy.dock_plan.current(policy.odometry)
    assert np.allclose(curve[-1],goal)
    assert policy.circle.clear(staging)
    assert np.linalg.norm(curve[-1,:2]-curve[0,:2])>=.079


def test_target_shift_recovery_is_bounded_and_returns_to_same_staging(policy):
    policy.odometry.source_pose=lambda a,p:np.asarray(p)
    curve=entry_curve([0,0,0],[.3,0,0]);policy.stage=3;policy.phase='entry'
    policy.dock_plan=DockPlan.make(0,[0,0,0],[0,0,0],curve,1,.1)
    policy._request_entry_recovery('target_shift')
    assert policy.phase=='recovery_brake'
    policy._start_recovery_exit(np.array([.12,0,0]),curve,np.zeros(3))
    assert policy.phase=='exit' and policy.recovery_exit and policy.entry_replans==1
    assert policy.dock_plan.poses[-1,0]==pytest.approx(.12)
    policy._complete_exit()
    assert policy.entry_replans==1 and policy.stage==2
    policy.entry_replans=2;policy._request_entry_recovery('target_shift')
    assert policy.terminal and policy.status=='v3_entry_replan_budget_exhausted'


def test_stale_semantic_source_never_updates_target_or_atlas(policy):
    source=SemanticSource(SimpleNamespace(sequence=0,time_s=0.),0,(0,0,0),'board',policy.epoch)
    class Worker:
        def poll(self):return [dict(source=source,error=None,detections=[],relevance_scores={'board':[.2,.3,.4]})]
        def submit(self,source):return True
    policy.semantic_worker=Worker()
    policy.update_semantics(SimpleNamespace(time_s=10.,sequence=10),np.zeros(3))
    assert not policy.atlas.views and policy.target.fix is None
    assert not policy.semantic_records[-1]['accepted']


def test_full_signed_control_loop_arrival_and_exit(config):
    """Synthetic integration, explicitly separate from actual camera navigation."""
    p=CircularNavigationPolicy(config,'board');p.odometry.source_pose=lambda a,q:np.asarray(q)
    p.grid.time=.1;p.grid.free_at.fill(.1);p.grid.occupied.fill(False);p.grid.revision+=1
    curve=entry_curve([0,0,0],[.12,0,0]);p.stage=3;p.phase='entry'
    p.dock_plan=DockPlan.make(0,[0,0,0],[0,0,0],curve,0,.1);p.follower=PathFollower(curve)
    original_target=p.target
    fix=dict(sequence=0,time_s=.1)
    p.target=SimpleNamespace(fix=fix,confirmed=lambda now:True,candidate_pose=lambda d,o:curve[-1].copy())
    pose=curve[0].copy();receiver=V3Receiver(config,p.epoch);reversed_motion=False
    for tick in range(900):
        stamp=.1+tick/30
        p.grid.time=stamp;p.grid.current_pose=pose.copy();p.current_applied=receiver.applied.copy()
        if tick%3==0:
            fix.update(sequence=tick,time_s=stamp)
            stopped=np.max(abs(receiver.applied))<.005
            command=p._align(SimpleNamespace(time_s=stamp),pose,stopped)
            if p.terminal:
                assert p.status=='arrived_rgbd_confirmed'
                # The real tracker instance is restored for the inherited
                # category reset; no target geometry enters the exit path.
                p.target=original_target;p.set_goal('sink');receiver=V3Receiver(config,p.epoch)
            if p.stage==2:break
            issued=packet(config,p.epoch,command=command,phase=p.phase)
            issued.update(observation_time_s=stamp)
            issued['v3'].update(exit_authorized=p.phase=='exit',trajectory_id=p.dock_plan.identifier)
            assert receiver.offer(issued,stamp)
        applied=receiver.tick(stamp,abs(receiver.applied[0]),receiver.applied[1])
        reversed_motion |= applied[0]<0
        pose=advance(pose,applied,1/30)
    assert p.stage==2 and p.category=='sink' and p.leg==1
    assert reversed_motion and np.linalg.norm(pose[:2])<.02


def test_shutdown_finishes_inflight_source_before_final_counts():
    import threading
    started=threading.Event()
    class Detector:
        timeout_s=1.
        calls=0
        def detect(self,frame,category):
            started.set();time.sleep(.15);self.calls+=1;return []
    detector=Detector();worker=AsyncSemantics(detector)
    worker.submit(SemanticSource(SimpleNamespace(sequence=1),0,(0,0,0),'board','epoch'))
    assert started.wait(1.)
    assert worker.close(wait_s=1.)
    assert detector.calls==worker.completed==1 and not worker.thread.is_alive()
