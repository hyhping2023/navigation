"""Sparse sightings, foreground range ambiguity and two original brake failures."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from r16_tools.diagnostic_folders import resolve
from rgbnav.active_search import ActiveSearch
from rgbnav.bearing_navigation import bearing_observation_goals
from rgbnav.boundary_docking import target_view_goals
from rgbnav.clearance_recovery import RecoveryChecker
from rgbnav.contracts import load_config
from rgbnav.evaluation import read_json
from rgbnav.laser_bearing_targets import LaserBearingLandmark
from rgbnav.lidar_map import LidarMap
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.planning_clearance import PlanningChecker
from rgbnav.practical_navigator import PracticalNavigator
from scripts.replay_ray_refinement import RayReplay
from test_laser_bearings import view
from test_practical_motion import free_grid, geometry


PROJECT=Path(__file__).parents[1]


def config():return load_config(PROJECT/'config/method_r16_final.json')


def test_sparse_but_independent_classified_rays_can_confirm_a_static_object():
    c=config();target=LaserBearingLandmark(c)
    for y,t in ((0.,0.),(.4,4.),(.8,8.)):
        g,d=view(c,y,t,point=(3.,.35,.9));target.update([d],g,t)
    assert target.confirmed(8.) and target.object_position_verified
    assert target.center[:2]==pytest.approx([3.,.35],abs=.04)


def test_sparse_stationary_sightings_do_not_fabricate_geometric_identity():
    c=config();target=LaserBearingLandmark(c)
    for t in (0.,4.,8.):
        g,d=view(c,0.,t);target.update([d],g,t)
    assert not target.confirmed(8.) and not target.object_position_verified


def test_bearing_pockets_reserve_turn_space_and_meaningful_motion_without_carving():
    c=config();grid=free_grid(c)
    cells=np.indices(grid.seen.shape).transpose(1,2,0);xy=grid.xy(cells)
    grid.log_odds[(xy[:,:,0]>.65)&(xy[:,:,0]<1.)&(abs(xy[:,:,1])<.35)]=3.
    grid.seen[xy[:,:,1]>2.]=0.
    before={key:getattr(grid,key).copy() for key in grid.FIELDS}
    goals=bearing_observation_goals(grid,np.zeros(3),[0.,0.],[1.,0.])
    assert len(goals)
    for q in goals:
        assert .55<=np.linalg.norm(q[:2])<=1.75
        poses=np.tile(q[:3],(121,1));poses[:,2]+=np.linspace(-np.pi,np.pi,121)
        assert PlanningChecker(grid).batch_poses(poses,require_known=True).all()
    assert all(np.array_equal(value,getattr(grid,key)) for key,value in before.items())


def test_unconfirmed_observation_route_does_not_follow_a_fake_laser_object_range():
    c=config();grid=free_grid(c);selected=[]
    for false_range in (.8,4.):
        nav=PracticalNavigator(c);nav.latest_geometry=None
        target=SimpleNamespace(center=np.array([false_range,0.,1.]),confirmed=lambda t:False,
            pursuit=lambda t:dict(center_xyz=np.array([false_range,0.,1.])),
            bearing_hint=lambda t:(np.zeros(2),np.array([1.,0.])),object_position_verified=False)
        nav.plan_practical(grid,np.zeros(3),target,1.)
        assert nav.goal_role=='target_bearing_observation' and nav.range_verification_required
        assert nav.goal is not None and np.linalg.norm(nav.goal[:2])>=.55
        assert nav.plan_info['object_range_used_for_view_goal'] is False
        selected.append(nav.goal.copy())
    assert selected[0]==pytest.approx(selected[1])


def test_verified_target_inspection_also_keeps_full_observation_turn_space():
    c=config();grid=free_grid(c)
    cells=np.indices(grid.seen.shape).transpose(1,2,0);xy=grid.xy(cells)
    grid.log_odds[xy[:,:,0]>1.1]=4.
    goals=target_view_goals(grid,np.zeros(3),[1.5,0.],minimum_distance=.65,
        reserve_rotation=True,checker_factory=PlanningChecker,minimum_travel=.55)
    assert len(goals)
    for q in goals:
        assert np.linalg.norm(q[:2])>=.55
        poses=np.tile(q[:3],(121,1));poses[:,2]+=np.linspace(-np.pi,np.pi,121)
        assert PlanningChecker(grid).batch_poses(poses,require_known=True).all()


def original_stop(case_id):
    c=config();folder=PROJECT/'tests/fixtures/recorded_maps'/('bearing_stop_'+case_id);rows=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
    row=next(row for row in rows if row.get('failure')=='practical_braking_blocked');grid=LidarMap(c)
    with np.load(folder/f"frame_{row['frame']:06d}.npz") as z:
        for name in grid.FIELDS:setattr(grid,name,z[name].copy())
        grid.origin=z['origin'].copy();grid.time=row['time_s'];grid.uncertainty_m=float(z['pose_uncertainty_m'])
        grid.ray_refinement=RayReplay(folder,rows,c).context(row,z);base=z['map_from_base'].copy()
    pose=np.r_[base[:2,3],np.arctan2(base[1,0],base[0,0])]
    nav=PracticalNavigator(c);nav.scan_complete=True;nav.practical_phase='travel'
    nav._grid=grid;nav._pose=pose;nav.time_s=row['time_s'];nav.actuator_time=row['time_s']
    nav.actuator_velocity=np.asarray(row['controller_state']['safety_previous_velocity_vw']);nav.last_command=nav.actuator_velocity.copy()
    return c,grid,pose,nav,row


@pytest.mark.parametrize('case_id',['task_000095_a00','task_000058_a00'])
def test_original_new_scan_margin_intrusion_causes_a_certified_zero_command(case_id):
    c,grid,pose,nav,row=original_stop(case_id);previous=nav.safety_velocity.copy()
    assert not leased_motion_safe(RecoveryChecker(grid),pose,previous,[0.,0.])
    result=nav.output(row['controller_state']['practical_requested_before_gate_vw'],'original_requested_motion',{})
    assert result['failure'] is None and result['command_vw']==[0.,0.]
    assert nav.scan_recovery_pending and nav.scan_recovery_brakes==1
    state=result['controller_state'];assert state['recovery_hard_margin_m']==.05
    assert state['final_command_gate']['passed'] and result['command_lease']['command_vw']==[0.,0.]
    stop=RecoveryChecker(grid);stop.margin=.05
    assert leased_motion_safe(stop,pose,previous,[0.,0.])


def test_recovery_cannot_start_turning_before_the_robot_stops(monkeypatch):
    c,grid,pose,nav,row=original_stop('task_000058_a00')
    nav.output([.3,0.],'original_requested_motion',{})
    monkeypatch.setattr(nav.clearance_recovery,'plan',lambda *args:pytest.fail('Moving robot cannot start a recovery path'))
    target=SimpleNamespace(confirmed=lambda t:False,pursuit=lambda t:None)
    t=row['time_s']+.1;result=nav.step(grid,geometry(c,pose,t),target,t)
    assert result['command_vw']==[0.,0.] and nav.scan_recovery_pending


def test_recovery_does_not_use_smaller_clearance_when_the_stop_is_not_safe():
    c=config();grid=free_grid(c);grid.log_odds[tuple(grid.cells([0.,0.]))]=4.
    nav=PracticalNavigator(c);nav.scan_complete=True;nav._grid=grid;nav._pose=np.zeros(3);nav.time_s=1.
    result=nav.output([.2,0.],'unsafe_body',{})
    assert result['failure']=='practical_braking_blocked' and nav.scan_recovery_brakes==0


def test_unrelated_policy_failure_cannot_be_erased_by_recovery():
    c,grid,pose,nav,row=original_stop('task_000058_a00')
    result=nav.output([0.,0.],'semantic_failure',{},failure='target_not_reacquired')
    assert result['failure']=='target_not_reacquired' and nav.scan_recovery_brakes==0


def test_current_scan_stop_interventions_are_bounded():
    c,grid,pose,nav,row=original_stop('task_000058_a00');nav.scan_recovery_brakes=2
    result=nav.output([.3,0.],'original_requested_motion',{})
    assert result['failure']=='practical_braking_blocked' and nav.scan_recovery_brakes==2


def test_stopped_recovery_has_a_checked_forward_route_back_to_normal_clearance():
    c,grid,pose,nav,row=original_stop('task_000058_a00');nav.scan_recovery_pending=True
    nav.scan_recovery_started=row['time_s'];nav.actuator_velocity=np.zeros(2);nav.last_command=np.zeros(2)
    target=SimpleNamespace(confirmed=lambda t:False,pursuit=lambda t:None)
    result=nav.step(grid,geometry(c,pose,row['time_s']),target,row['time_s'])
    assert nav.clearance_recovery.active and not nav.scan_recovery_pending
    assert result['command_vw']==[0.,0.] and result['controller_state']['recovery_hard_margin_m']==.03
    assert nav.clearance_recovery.last_info['reverse_used'] is False
    assert RecoveryChecker(grid).batch_poses([nav.clearance_recovery.goal],require_known=True).all()


def test_planning_reserve_does_not_change_the_ordinary_execution_margin():
    c=config();grid=free_grid(c);ordinary=RecoveryChecker(grid).margin
    assert PlanningChecker(grid).margin==pytest.approx(ordinary+.04)
    assert RecoveryChecker(grid).margin==ordinary and grid.motion_margin==ordinary
    goals=ActiveSearch(c).goals(grid,np.zeros(3),0.)
    assert len(goals) and all(np.linalg.norm(q[:2])>=.5 for q in goals)


@pytest.mark.parametrize('field,value',[('scan_stop_margin_m',.01),('scan_stop_margin_m',.2),
    ('scan_stop_margin_m',float('nan')),('planning_extra_margin_m',-.01)])
def test_invalid_recovery_or_planning_margins_are_rejected(tmp_path,field,value):
    c=config();c['practical_motion'][field]=value;file=tmp_path/'invalid.json';file.write_text(json.dumps(c))
    with pytest.raises(ValueError):load_config(file)
