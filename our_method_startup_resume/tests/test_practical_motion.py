"""New task tolerance does not weaken body clearance or allow stale motion."""
from pathlib import Path
from types import SimpleNamespace
import copy
import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.curvature_map import advance
from rgbnav.geometry import base_from_camera
from rgbnav.lidar_map import LidarMap
from rgbnav.motion_lease import CommandLease,LeasedExecutor,leased_motion_safe,discrete_motion_commands
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.trajectory_follower import TrajectoryFollower
from rgbnav.clearance_recovery import RecoveryChecker
from rgbnav.joint_docking import joint_docking_route
from rgbnav.arc_planner import checked_arc_prefix


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def packet(stamp=0.,**changes):
    result=dict(epoch='episode',observation_time_s=stamp,valid_for_s=.2,command_vw=[.2,.3])
    result.update(changes);return result


def test_receiver_timer_stops_without_any_inference_reply():
    c=config();executor=LeasedExecutor(c['execution'],'episode')
    assert executor.lease.offer(packet(),0.)
    velocity=np.zeros(2);trace=[];delta=np.asarray(c['execution']['max_command_delta_per_control'])
    for tick in range(30):
        stamp=tick/30;_,desired=executor.step([.2,.3],stamp,velocity,abs(velocity[0]),velocity[1])
        velocity+=np.clip(desired-velocity,-delta,delta);trace.append((stamp,desired.copy(),velocity.copy()))
    assert all(np.array_equal(d,[0.,0.]) for t,d,v in trace if t>=.2)
    assert np.max(abs(trace[-1][2]))==0.


@pytest.mark.parametrize('change',[{'epoch':'old'}, {'observation_time_s':.1}, {'valid_for_s':.3},
    {'command_vw':[np.nan,0.]},{'valid_for_s':0.}])
def test_bad_or_future_packet_cannot_authorize_motion(change):
    lease=CommandLease('episode',.2);assert not lease.offer(packet(**change),0.)
    assert np.array_equal(lease.command(0.),[0.,0.])


def test_duplicate_reply_cannot_extend_the_source_expiry():
    lease=CommandLease('episode',.2);assert lease.offer(packet(),.05)
    assert not lease.offer(packet(),.19)
    assert np.array_equal(lease.command(.2),[0.,0.])


def test_prefix_matches_discrete_ramp_and_complete_stop():
    c=config();sequence=discrete_motion_commands(c['execution'],[.17,-.24],[.3,.6],.2+1/30)
    delta=np.asarray(c['execution']['max_command_delta_per_control'])
    assert sequence[0]==pytest.approx([.19,-.19])
    assert np.all(abs(np.diff(np.vstack(([.17,-.24],sequence)),axis=0))<=delta+1e-9)
    assert sequence[-1]==pytest.approx([0.,0.])


def free_grid(c):
    grid=LidarMap(c);grid.seen.fill(1.);grid.log_odds.fill(-2.)
    return grid


def test_arc_tracker_follows_a_curve_then_a_reserved_turn_without_reverse():
    c=config();grid=free_grid(c);follower=TrajectoryFollower(c)
    path=np.array([[0.,0.,0.],advance([0.,0.,0.],[.55,.55],1.),
        advance([0.,0.,0.],[.55,.55],1.)])
    path[-1,2]+=.6
    pose=path[0].copy();velocity=np.zeros(2);delta=np.asarray(c['execution']['max_command_delta_per_control'])
    for tick in range(160):
        command,info=follower.command(pose,path,velocity)
        assert command[0]>=0. and leased_motion_safe(RecoveryChecker(grid),pose,velocity,command)
        for _ in range(3):
            velocity+=np.clip(command-velocity,-delta,delta);pose=advance(pose,velocity,1/30)
        if follower.cursor==len(path)-1 and np.max(abs(velocity))<.005:break
    assert tick<159 and np.linalg.norm(pose[:2]-path[-1,:2])<.035
    assert abs(pose[2]-path[-1,2])<.065


@pytest.mark.parametrize('kind',['unknown','laser_obstacle'])
def test_joint_plan_cannot_accept_a_blocked_terminal_body(kind):
    c=config();grid=free_grid(c);front=dict(center_xy=np.array([1.4,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.)
    cell=tuple(grid.cells([.8,0.]))
    if kind=='unknown':grid.seen[cell]=0.
    if kind=='laser_obstacle':grid.log_odds[cell]=3.
    if kind=='low_obstacle':grid.rgb_height_occupied[cell]=1.
    before=grid.log_odds.copy()
    path,complete,info,selected=joint_docking_route(grid,np.array([0.,0.,0.]),front,
        np.array([[.8,0.,0.,0.]]),budget_s=.3,lateral_limit_m=.12)
    assert not complete and selected is None and np.array_equal(before,grid.log_odds)


def test_joint_plan_checks_complete_actual_connection_at_ordinary_padding():
    c=config();grid=free_grid(c);front=dict(center_xy=np.array([1.4,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.)
    path,complete,info,selected=joint_docking_route(grid,np.array([0.,-.6,.5]),front,
        np.array([[.8,.06,0.,0.]]),budget_s=.65,lateral_limit_m=.12)
    assert complete,info
    assert checked_arc_prefix(RecoveryChecker(grid),path)[1] is None
    assert selected==pytest.approx(path[-1]) and grid.motion_margin>=.07


def fixture(monkeypatch):
    c=config();grid=free_grid(c);nav=PracticalNavigator(c);nav.scan_complete=True
    nav.practical_phase='travel';nav.station_phase='travel'
    front=dict(center_xy=np.array([1.,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.,
        geometry_ready=True,center_complete=True,ready=True,last_seen_s=0.,range_sensor_time_s=0.)
    target=SimpleNamespace(center=np.array([1.,0.,1.]),confirmed=lambda stamp:True,pursuit=lambda stamp:None,
        visual_last_seen=0.,last_seen=0.,bearing_error=lambda pose,t:np.arctan2(-pose[1],1.-pose[0])-pose[2])
    def refresh(g,geometry,target,t):
        nav.latest_geometry=copy.deepcopy(front);nav.latest_geometry['range_sensor_time_s']=t
    monkeypatch.setattr(nav,'refresh_geometry',refresh)
    return c,grid,nav,target,front


def geometry(c,pose,t):
    base=np.eye(4);cs,sn=np.cos(pose[2]),np.sin(pose[2]);base[:2,:2]=[[cs,-sn],[sn,cs]];base[:2,3]=pose[:2]
    return SimpleNamespace(tracked=True,map_from_base=base,map_from_camera=base@base_from_camera(c['camera']),
        lidar_time_s=t,lidar_diagnostics=dict(accepted=True,inliers=300,rmse_m=.005,condition=2.))










def test_laser_map_corrects_old_obstacle_only_with_new_independent_free_views():
    from test_v7_lidar import geometry as scan_geometry
    c=config();c['rgb_height_guard']['enabled']=False;c['ray_refinement']['enabled']=False
    grid=LidarMap(c);grid.update(scan_geometry(c,[[.5,0.,0.]],time=0.),0.)
    old=tuple(grid.cells([.7,0.]));assert grid.layers()[1][old]
    for t in (1.,1.1,1.2):grid.update(scan_geometry(c,[[1.2,0.,0.]],time=t),t)
    assert grid.layers()[1][old]  # Stationary repetition cannot erase evidence.
    grid.update(scan_geometry(c,[[1.2,0.,0.]],time=1.3,x=.05),1.3)
    assert not grid.layers()[1][old] and grid.stats['occupancy_corrections_total']>0
    assert grid.layers()[1][tuple(grid.cells([1.45,0.]))]


def test_estimator_accounts_for_receiver_expiry_after_a_gap_without_updates():
    nav=PracticalNavigator(config());nav.actuator_time=0.;nav.command_issued_at=0.
    nav.last_command=np.array([.3,.6]);nav.actuator_velocity=np.array([.3,.6])
    nav.update_actuator_velocity(1.)
    assert nav.actuator_velocity==pytest.approx([0.,0.])


def test_original_failure_map_rejects_command_with_an_unsafe_early_braking_branch():
    import json
    from r16_tools.replay import restore
    from scripts.replay_ray_refinement import RayReplay
    project=Path(__file__).parents[1]
    folder=project/'tests/fixtures/v76_early_braking'
    if not folder.exists():pytest.skip('Original source map unavailable')
    rows=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
    source=next(r for r in rows if r['frame']==184);c=config()
    grid,_=restore(folder,rows,source,c);checker=RecoveryChecker(grid)
    # Recorded mathematical counterexample at the original map's19.9s replay.
    pose=np.array([.03263434554828916,1.3317329182898685,1.2999182284738404])
    previous=np.array([.115,-.375]);desired=np.array([.25,-.75])
    sequence=discrete_motion_commands(c['execution'],previous,desired,.2+1/30)
    assert checker.controls(pose,sequence,1/30,brake=False)  # Old end-only test passes.
    assert not leased_motion_safe(checker,pose,previous,desired)
