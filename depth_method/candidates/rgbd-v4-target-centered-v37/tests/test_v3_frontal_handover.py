"""Stage two owns observed frontal geometry, terminal pose and entry authority."""
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy
from rgbd_v3.frontal_handover import projected_entry, straight_path, straight_clear, StraightFollower
from rgbd_v3.trajectory import DockPlan, path_clear, validation_samples


def measured(policy, goal=(.45, 0., 0.)):
    goal = np.asarray(goal, float)
    support = SimpleNamespace(extent=None, source=dict(time_s=1.9), planning_geometry=lambda fix:None)
    policy.target = SimpleNamespace(fix=dict(sequence=19,time_s=1.9,geometry_source_time_s=1.9,
        geometry_source_sequence=19,geometry_reused=False,finite_surface_validated=True),
        complete_anchor=True,current_support=support,confirmed=lambda stamp:True,
        candidate_pose=lambda gap,lateral:goal+np.array([-(gap-.12),lateral,0.]))
    return policy.target


def verify(policy):
    measured(policy)
    f=policy.frontal;f.active=True;f.state='verify';f.observe_since=1.;f.reference_time=1.9
    goal=policy.target.candidate_pose(.12,0.)
    f.reference=DockPlan.make(0,np.zeros(3),goal,goal[None],19,1.9)
    curve=straight_path(np.zeros(3),goal)
    f.candidate=DockPlan.make(0,np.zeros(3),np.zeros(3),curve,19,1.9)
    policy.dock_plan=f.candidate;policy.phase='frontal_verify';policy.stage=2
    return f


def frame(stamp=2.):return SimpleNamespace(time_s=stamp,sequence=round(stamp*10))


def test_xy_arrival_alone_cannot_enter_stage3(policy):
    f=verify(policy)
    command=f.command(policy,frame(),np.array([0.,0.,.15]),True)
    assert policy.stage==2 and not policy.entry_committed
    assert command[0]==0 and command[1]<0
    assert f.observe_since is None


def test_lateral_arrival_error_returns_to_stage2_position_following(policy):
    f=verify(policy)
    assert not f.command(policy,frame(),np.array([0.,.02,0.]),True).any()
    assert policy.stage==2 and f.state=='pose_route' and not policy.entry_committed


def test_moving_receiver_cannot_commit_entry(policy):
    f=verify(policy)
    assert not f.command(policy,frame(),np.zeros(3),False).any()
    assert policy.stage==2 and not policy.entry_committed


def test_new_identity_confirmation_does_not_refresh_old_geometry(policy):
    measured(policy);p=policy.frontal;p.observe_since=1.
    policy.target.fix.update(geometry_reused=True,geometry_source_time_s=.1,geometry_source_sequence=1)
    assert p._sample(policy,frame(),np.zeros(3)) is None
    assert policy.target.fix['geometry_source_time_s']==.1


def test_old_geometry_cannot_collect_three_new_semantic_frames(policy):
    measured(policy);f=policy.frontal;f.observe_since=1.
    policy.target.fix.update(geometry_reused=True,geometry_source_time_s=.1)
    for seq,stamp in [(20,2.),(25,2.5),(30,3.)]:
        policy.target.fix.update(sequence=seq,time_s=stamp)
        assert not f._collect(policy,frame(stamp),np.zeros(3))
    assert f.reference is None and not f.samples


def test_three_independent_current_geometry_sources_are_required(policy):
    measured(policy);f=policy.frontal;f.observe_since=.5
    for i,(seq,stamp) in enumerate([(10,1.),(15,1.5),(20,2.)]):
        policy.target.fix.update(sequence=seq,time_s=stamp,geometry_source_time_s=stamp,geometry_source_sequence=seq)
        assert f._collect(policy,frame(stamp),np.zeros(3)) is (i==2)
    assert [s['time_s'] for s in f.reference_sources]==[1.,1.5,2.]
    assert f.reference_time==2. and len(f.reference_sources)==3


def test_repeat_of_one_geometry_source_does_not_count_as_independent(policy):
    measured(policy);f=policy.frontal;f.observe_since=1.
    for stamp in (2.,2.1,2.2):assert not f._collect(policy,frame(stamp),np.zeros(3))
    assert len(f.samples)==1 and f.reference is None


def test_current_extent_can_refresh_geometry_without_relabeling_old_anchor(policy):
    measured(policy);f=policy.frontal;f.observe_since=1.
    policy.target.fix.update(geometry_reused=True,geometry_source_time_s=.1)
    policy.target.current_support.extent=SimpleNamespace(source=dict(time_s=1.9,sequence=19))
    policy.target.current_support.planning_geometry=lambda fix:dict(time_s=1.9)
    sample=f._sample(policy,frame(),np.zeros(3))
    assert sample['kind']=='current_extent_and_support' and sample['stamp']==1.9
    assert policy.target.fix['geometry_source_time_s']==.1


def test_inconsistent_geometry_cannot_form_a_reference(policy):
    measured(policy);f=policy.frontal;f.observe_since=.5
    for seq,stamp,offset in [(10,1.,0.),(15,1.5,.08),(20,2.,-.08)]:
        policy.target.fix.update(sequence=seq,time_s=stamp,geometry_source_time_s=stamp,geometry_source_sequence=seq)
        policy.target.candidate_pose=lambda gap,lateral,offset=offset:np.array([.45,offset,0.])
        assert not f._collect(policy,frame(stamp),np.zeros(3))
    assert f.reference is None


def test_stopped_handover_requires_fresh_semantic_confirmation(policy):
    f=verify(policy);policy.target.fix['time_s']=.9
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and not policy.entry_committed


def test_stopped_handover_requires_current_range_geometry(policy):
    f=verify(policy);policy.target.fix['geometry_source_time_s']=.9
    policy.target.current_support.source['time_s']=.9
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and not policy.entry_committed


def test_valid_handover_commits_one_straight_entry_without_stage3_turn(policy):
    f=verify(policy)
    command=f.command(policy,frame(),np.zeros(3),True)
    assert not command.any() and policy.stage==3 and policy.phase=='entry' and policy.entry_committed
    poses,_=policy.dock_plan.current(policy.odometry)
    assert np.ptp(poses[:,1])==0 and np.ptp(poses[:,2])==0
    assert isinstance(policy.follower,StraightFollower)
    command=policy._align(frame(2.1),np.zeros(3),True)
    assert 0<command[0]<=.03 and abs(command[1])<1e-10
    assert policy._lease_safe(np.zeros(3),np.zeros(2),command)


def test_new_target_heading_is_aligned_in_stage2_before_fresh_view(policy):
    f=verify(policy)
    policy.target.candidate_pose=lambda gap,lateral:np.array([.45-(gap-.12),lateral,.03])
    command=f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and command[0]==0 and command[1]>0 and f.observe_since is None


def test_large_new_target_shift_requires_observation_before_commit(policy):
    f=verify(policy)
    policy.target.candidate_pose=lambda gap,lateral:np.array([.55,0.,0.])
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and f.state=='view_select' and not policy.entry_committed


def test_actual_map_obstacle_vetoes_frontal_commit(policy):
    f=verify(policy);ij=policy.grid.cells(np.array([[.70,0.]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.hit_z[tuple(ij)]=.8;policy.grid.revision+=1
    before=policy.grid.occupied.copy()
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and not policy.entry_committed and f.state=='select'
    assert np.array_equal(before,policy.grid.occupied)


def test_unknown_map_vetoes_frontal_commit(policy):
    f=verify(policy);ij=policy.grid.cells(np.array([[.70,0.]]))[0]
    policy.grid.free_at[ij[0],ij[1],0]=-np.inf;policy.grid.revision+=1
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.stage==2 and not policy.entry_committed


def blocked_selection(policy):
    f=verify(policy);f.state='select';policy.phase='frontal_select'
    ij=policy.grid.cells(np.array([[.6,0.]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.hit_z[tuple(ij)]=.8;policy.grid.revision+=1
    assert not f._select(policy,frame(),np.zeros(3))
    return f


def test_same_failed_geometry_is_not_searched_every_frame(policy):
    f=blocked_selection(policy);checker=policy.checker._with_extra(.0165);count=checker.query_count
    policy.grid.revision+=1;policy.grid.time=2.5
    assert not f._select(policy,frame(2.5),np.zeros(3))
    assert checker.query_count==count and f.last['unchanged_failed_search_reused']


def test_real_occupancy_change_invalidates_failed_search_cache(policy):
    f=blocked_selection(policy);checker=policy.checker._with_extra(.0165);count=checker.query_count
    ij=policy.grid.cells(np.array([[3.,3.]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.revision+=1
    f._select(policy,frame(2.5),np.zeros(3))
    assert checker.query_count>count


def test_changed_unknown_evidence_invalidates_failed_search_cache(policy):
    f=blocked_selection(policy);checker=policy.checker._with_extra(.0165);count=checker.query_count
    ij=policy.grid.cells(np.array([[3.,3.]]))[0]
    policy.grid.free_at[ij[0],ij[1],0]=-np.inf;policy.grid.revision+=1
    f._select(policy,frame(2.5),np.zeros(3))
    assert checker.query_count>count


def test_measured_pose_change_invalidates_failed_search_cache(policy):
    f=blocked_selection(policy);checker=policy.checker._with_extra(.0165);count=checker.query_count
    f._select(policy,frame(2.5),np.array([0.,.02,0.]))
    assert checker.query_count>count


def test_frontal_candidate_keeps_goal_and_handover_on_same_axis(policy):
    f=verify(policy);f.state='select'
    assert f._select(policy,frame(),np.zeros(3))
    poses,handover=policy.dock_plan.current(policy.odometry)
    heading=np.array([np.cos(handover[2]),np.sin(handover[2])])
    assert abs(np.cross(heading,poses[-1,:2]-handover[:2]))<1e-9
    assert np.ptp(poses[:,2])==0 and not policy.entry_committed and policy.stage==2


def test_observation_retries_choose_a_distinct_measured_view(policy):
    measured(policy);f=policy.frontal
    assert f._view(policy,frame(),np.zeros(3))
    previous=f.candidate.staging.copy()
    assert f._view(policy,frame(2.5),previous)
    assert np.linalg.norm(previous[:2]-f.candidate.staging[:2])>=.08
    assert not f._view(policy,frame(3.),previous)


def test_reference_original_age_is_not_extended_by_semantics(policy):
    f=verify(policy);f.reference_time=-20.
    f.command(policy,frame(),np.zeros(3),True)
    assert f.state=='view_select' and not policy.entry_committed


@pytest.mark.parametrize('yaw',[0.,.4,-1.])
def test_projected_entry_is_straight_and_inside_original_arrival_window(policy,yaw):
    pose=np.array([0.,0.,yaw]);h=np.array([np.cos(yaw),np.sin(yaw)])
    goal=np.array([*(.2*h),yaw+.01])
    path=projected_entry(pose,goal,.12,policy.v3)
    assert path is not None and np.ptp(path[:,2])==0
    assert np.allclose(path[-1,:2],goal[:2])


def test_straight_entry_follower_refuses_large_heading_correction():
    path=straight_path(np.zeros(3),np.array([.2,0.,0.]))
    command,done=StraightFollower(path).command(np.array([0.,0.,.1]),.03)
    assert not done and not command.any()


@pytest.mark.parametrize('obstacle',[False,True])
def test_endpoint_first_cover_retains_original_acceptance(policy,obstacle):
    path=straight_path(np.zeros(3),np.array([.3,0.,0.]))
    if obstacle:
        ij=policy.grid.cells(np.array([[.5,0.]]))[0];policy.grid.occupied[ij[0],ij[1],0]=True
        policy.grid.hit_z[tuple(ij)]=.8;policy.grid.revision+=1
    active=policy.checker._with_extra(.0165)
    original=bool(active.batch_poses(path).all())
    assert straight_clear(policy.checker,path)==original
    assert original is (not obstacle)


def test_runtime_observation_dispatch_uses_frontal_stage2(policy,monkeypatch):
    from femto_dev.navigation import NativeFrame
    rgb=policy.config['development']['rgb'];depth=policy.config['development']['depth']
    source=NativeFrame(np.zeros((rgb['height'],rgb['width'],3),np.uint8),
                      np.ones((depth['height'],depth['width']),np.float32),2.,2.,2.,20)
    monkeypatch.setattr(policy.adapter,'aligned_depth_grid',lambda frame:frame)
    monkeypatch.setattr(policy.odometry,'step',lambda frame:SimpleNamespace(tracked=True,
        pose=np.zeros(3),inliers=100,reason='dispatch_test',depth_residual_m=0.))
    monkeypatch.setattr(policy.grid,'integrate',lambda *args:None)
    monkeypatch.setattr(policy,'update_semantics',lambda *args:None)
    called=[]
    monkeypatch.setattr(policy.frontal,'command',lambda owner,frame,pose,stopped:
                        called.append((owner,frame,pose.copy(),stopped)) or np.zeros(2))
    packet=policy.observe_and_decide(source,np.zeros(2))
    assert len(called)==1 and called[0][0] is policy and called[0][1] is source
    assert called[0][3] and np.array_equal(called[0][2],np.zeros(3))
    assert packet['stage']==2 and packet['command_vw']==[0.,0.]


@pytest.mark.parametrize("start,goal",[([0.,0.,0.],[np.nan,0.,0.]),([0.,0.,0.],[-.1,0.,0.]),([0.,0.,0.],[.2,.1,0.]),([0.,0.,0.],[.2,0.,.1])])
def test_invalid_straight_geometry_is_rejected(start,goal):
    assert straight_path(start,goal) is None


def test_expired_geometry_stops_pose_route_before_motion(policy):
    f=verify(policy);f.state='pose_route';f.reference_time=-20.
    assert not f.command(policy,frame(),np.zeros(3),True).any()
    assert f.state=='view_select' and policy.stage==2 and not policy.entry_committed


def test_failed_entries_keep_original_two_attempt_budget(policy):
    f=verify(policy);policy.entry_replans=1
    ij=policy.grid.cells(np.array([[.70,0.]]))[0]
    policy.grid.occupied[ij[0],ij[1],0]=True;policy.grid.hit_z[tuple(ij)]=.8;policy.grid.revision+=1
    f.command(policy,frame(),np.zeros(3),True)
    assert policy.terminal and policy.entry_replans==2
    assert not policy.entry_committed and policy.status=='v3_entry_replan_budget_exhausted'
