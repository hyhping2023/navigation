"""Continuous travel, true curved sweeps, final-only slowing and fresh geometry."""
import math
from pathlib import Path
import numpy as np
import pytest
from rgbnav.actions import CurvatureExecutor
from rgbnav.contracts import load_config,Geometry
from rgbnav.curvature_map import CurvatureMap,ArcChecker,advance
from rgbnav.curvature_targets import BearingLandmark
from rgbnav.curvature_navigator import CurvatureNavigator
from rgbnav.predictive_controller import PredictiveController
from rgbnav.arc_planner import ArcPlanner
from rgbnav.geometry import base_from_camera


@pytest.fixture
def config():return load_config(Path(__file__).parents[1]/"config/method_r16_final.json")


def open_grid(config):
    grid=CurvatureMap(config);grid.seen.fill(1.);return grid


def geo(config,x=0.,y=0.,yaw=0.):
    pose=np.eye(4);c,s=math.cos(yaw),math.sin(yaw)
    pose[:2,:2]=[[c,-s],[s,c]];pose[:2,3]=[x,y]
    camera=pose@base_from_camera(config["camera"])
    return Geometry(np.ones((480,640),np.float32),camera,pose,True,100)


def target(config):
    memory=BearingLandmark(config)
    for t in (0.,.5,1.):memory.observations.append((t,np.array([2.,0.,.8])))
    memory.last_seen=1.;memory.visual_bearing_map=0.
    for t in (.5,1.):memory.center_samples.append((t,np.array([2.,0.,.8])))
    assert memory.confirmed(1.)
    return memory


def test_exact_differential_drive_arc_and_reverse():
    assert np.allclose(advance([0,0,0],(.25,.25),2*math.pi),[1,1,math.pi/2])
    assert np.allclose(advance([0,0,0],(-.2,0),2.),[-.4,0,0])


def test_curvature_executor_preserves_both_axes(config):
    executor=CurvatureExecutor(config["execution"])
    _,value=executor.step([.25,.4],0.,[.2,.3],.2,.3)
    assert np.allclose(value,[.25,.4])
    _,value=executor.step([.25,-.4],.1,[.25,.4],.25,.4)
    assert np.allclose(value,[.25,-.4])


def test_longitudinal_reversal_still_brakes(config):
    executor=CurvatureExecutor(config["execution"])
    executor.step([.2,.3],0.,[0,0],0.,0.)
    _,value=executor.step([-.1,.2],1.,[.2,.3],.2,.3)
    assert np.array_equal(value,[0.,0.])


def test_curved_executor_rejects_nonfinite_and_overspeed(config):
    executor=CurvatureExecutor(config["execution"])
    for value in ([config['execution']['linear_speed_m_s']+.01,.2],[.1,config['execution']['angular_speed_rad_s']+.01],[float('nan'),0]):
        with pytest.raises(ValueError):executor.step(value,0.,[0,0],0.,0.)


def test_curved_sweep_checks_between_clear_endpoints(config):
    grid=open_grid(config);cell=grid.cells([.70,.29]);grid.log_odds[tuple(cell)]=3.
    check=ArcChecker(grid);end=advance([0,0,0],(.25,.25),2*math.pi)
    assert check.pose([0,0],0.)[0] and check.pose(end[:2],end[2])[0]
    assert not check.motion([0,0,0],(.25,.25),2*math.pi)


def test_curved_sweep_checks_outer_rectangular_corner(config):
    grid=open_grid(config);cell=grid.cells([1.12,.32]);grid.log_odds[tuple(cell)]=3.
    check=ArcChecker(grid)
    assert not check.motion([0,0,0],(.25,.25),2*math.pi)


def test_unknown_space_stays_blocked_for_curved_travel(config):
    grid=CurvatureMap(config)
    assert not ArcChecker(grid).motion([0,0,0],(.2,.3),1.)


def test_soft_global_drift_does_not_invalidate_local_footprint(config):
    grid=open_grid(config);grid.uncertainty_m=.16
    grid.log_odds[tuple(grid.cells([.42,0]))]=3.
    checker=ArcChecker(grid)
    assert checker.margin==pytest.approx(.065)
    assert checker.pose([0,0],0.)[0]
    assert not checker.motion([0,0,0],(.2,0),1.)


def test_hard_footprint_obstacle_cannot_be_ignored(config):
    grid=open_grid(config);grid.log_odds[tuple(grid.cells([.25,.15]))]=3.
    assert not ArcChecker(grid).pose([0,0],0.)[0]


def test_only_repeated_fresh_free_evidence_can_clear_old_occupancy(config):
    grid=open_grid(config);cell=grid.cells([1.,0.]);flat=np.ravel_multi_index(cell,grid.seen.shape)
    grid.log_odds[tuple(cell)]=3.;grid.record_evidence([],np.array([flat]),0.)
    grid.time=.1;grid.record_evidence(np.array([flat]),[],.1)
    assert grid.layers()[1][tuple(cell)]
    grid.time=.2;grid.record_evidence(np.array([flat]),[],.2)
    assert not grid.layers()[1][tuple(cell)]
    grid.time=2.
    assert grid.layers()[1][tuple(cell)]


def test_mppi_does_not_brake_for_intermediate_waypoint(config):
    grid=open_grid(config);controller=PredictiveController(config);controller.last_command=np.array([.25,0.])
    path=np.array([[0,0,0],[.5,0,0],[1.,0,0],[2.,0,0]])
    command,info=controller.command(grid,np.array([.49,0,0]),path,np.array([2.,0,0]))
    assert command[0]>.18
    assert info["speed_limit_m_s"]==config["execution"]["linear_speed_m_s"]


def test_mppi_returns_actual_curve_and_validates_it(config):
    grid=open_grid(config);controller=PredictiveController(config);controller.last_command=np.array([.15,0.])
    path=np.array([[0,0,0],[.4,0,.1],[.7,.2,.5],[.8,.5,1.2]])
    command,info=controller.command(grid,np.array([0.,0.,0.]),path,np.array([.8,.5,1.2]))
    assert command[0]>.1 and command[1]>.03
    assert ArcChecker(grid).controls([0,0,0],command[None],.25)


def test_mppi_blocks_real_obstacles_and_keeps_limits(config):
    grid=open_grid(config);grid.log_odds[tuple(grid.cells([.25,.15]))]=3.
    controller=PredictiveController(config)
    command,_=controller.command(grid,np.zeros(3),np.array([[0,0,0],[1,0,0]]),np.array([1,0,0]))
    assert np.array_equal(command,[0.,0.])




def test_final_image_bearing_compensates_robot_rotation(config):
    memory=target(config);memory.visual_bearing_map=.4
    assert memory.bearing_error(np.array([0.,0.,.1]),1.)==pytest.approx(.3)
    assert memory.bearing_error(np.array([0.,0.,.3]),1.)==pytest.approx(.1)


def test_global_planner_uses_real_curved_edges(config):
    grid=open_grid(config)
    path,complete,info,goal=ArcPlanner(config).plan(grid,[0,0,0],[[.8,.4,.4,0.]])
    assert complete and goal is not None
    assert any(np.linalg.norm(b[:2]-a[:2])>1e-5 and abs(b[2]-a[2])>1e-5 for a,b in zip(path[:-1],path[1:]))


def test_target_priority_requires_a_known_standing_candidate(config):
    grid=CurvatureMap(config)
    cells=grid._indices(grid.footprint(np.zeros(2),0.,.15));grid.seen[cells[:,0],cells[:,1]]=1.
    nav=CurvatureNavigator(config);result=nav.step(grid,geo(config),target(config),1.)
    assert result["controller_state"]["scan_exit_reason"]!="confirmed_target_priority"


def test_close_approach_refines_without_minimum_travel_gate(config,monkeypatch):
    grid=open_grid(config);nav=CurvatureNavigator(config);memory=target(config);memory.last_seen=2.
    nav.scan_complete=True;nav.mode="approach";nav.plan_complete=True
    memory.center_samples.append((2.,np.array([2.,0.,.8])))
    nav.plan_start=np.array([0.,0.,0.]);nav.last_plan=0.;nav.last_target_center=memory.center.copy()
    nav.goal=np.array([.2,0.,0.]);nav.path_se2=np.array([[0.,0.,0.],[.2,0.,0.]])
    calls=[]
    def refine(g,pose,t,stamp,*,docking=False):
        calls.append(docking);nav.goal=np.array([.35,0.,0.]);nav.plan_complete=True
        nav.path_se2=np.array([pose,nav.goal]);nav.plan_start=pose.copy();nav.last_plan=stamp
        nav.dock_refined=True;nav.goal_role='precision'
    monkeypatch.setattr(nav,"replan",refine)
    nav.step(grid,geo(config),memory,2.)
    nav.step(grid,geo(config,x=.01),memory,2.1)
    assert calls==[True] and nav.dock_refined


def test_optical_image_center_maps_to_forward_base_heading(config,monkeypatch):
    from rgbnav.landmarks import LandmarkMemory
    mask=np.zeros((480,640),bool);mask[230:251,310:331]=True
    def accept(memory,detections,geometry,time_s):
        memory.last_seen=time_s;memory.last_mask=mask
    monkeypatch.setattr(LandmarkMemory,"update",accept)
    memory=BearingLandmark(config);memory.update([],geo(config,yaw=.4),1.)
    assert memory.visual_bearing_map==pytest.approx(.4,abs=1e-5)
    assert memory.bearing_error(np.array([0.,0.,.6]),1.)==pytest.approx(-.2,abs=1e-5)


def ready_nav(config,role='precision'):
    nav=CurvatureNavigator(config);nav.scan_complete=True;nav.mode='approach'
    nav.plan_complete=True;nav.plan_start=np.zeros(3);nav.goal=np.zeros(3)
    nav.path_se2=np.array([[0.,0.,0.]])
    nav.last_plan=1.;nav.goal_role=role;nav.dock_refined=role=='precision'
    return nav


def near_target(config,bearing=0.,distance=.8):
    memory=target(config);memory.landmark=np.array([distance,0.,.8])
    memory.center_samples.clear()
    for t in (.5,1.):memory.center_samples.append((t,memory.landmark.copy()))
    memory.visual_bearing_map=bearing
    return memory


def test_transit_goal_at_robot_can_never_arrive(config):
    nav=ready_nav(config,'transit');memory=near_target(config)
    nav.arrival_stamps.add(.5)
    result=nav.step(open_grid(config),geo(config),memory,1.)
    assert not result['terminal'] and result['controller_state']['goal_role']=='transit'


@pytest.mark.parametrize('range_m',[.4,1.14])
def test_final_goal_requires_valid_object_range(config,range_m):
    nav=ready_nav(config);memory=near_target(config,distance=range_m);nav.arrival_stamps.add(.5)
    assert not nav.step(open_grid(config),geo(config),memory,1.)['terminal']


def test_final_goal_requires_reliable_fresh_depth_center(config):
    nav=ready_nav(config);memory=near_target(config);memory.center_samples.clear()
    nav.arrival_stamps.add(.5)
    assert not nav.step(open_grid(config),geo(config),memory,1.)['terminal']


def test_final_goal_faces_segmentation_center(config):
    nav=ready_nav(config);memory=near_target(config,bearing=.3);nav.arrival_stamps.add(.5)
    result=nav.step(open_grid(config),geo(config),memory,1.)
    assert not result['terminal'] and result['command_vw'][1]>.1
    memory.visual_bearing_map=0.
    nav.arrival_stamps.add(.5)
    assert nav.step(open_grid(config),geo(config),memory,1.1)['terminal']


def test_confirmed_target_never_uses_semantic_frontiers(config,monkeypatch):
    nav=CurvatureNavigator(config);grid=CurvatureMap(config)
    def forbidden(*args):raise AssertionError('semantic search after target confirmed')
    monkeypatch.setattr(nav,'frontier_goals',forbidden)
    nav.replan(grid,np.zeros(3),target(config),1.,docking=True)
    assert nav.goal_role=='transit' and not nav.plan_complete
    assert not len(nav.path_se2)


def test_scan_does_not_exit_for_only_coarse_standoff(config,monkeypatch):
    nav=CurvatureNavigator(config)
    def goals(grid,pose,center,*,precision=False):
        return np.empty((0,4)) if precision else np.array([[.1,0,0,.4]])
    monkeypatch.setattr(nav,'standing_goals',goals)
    result=nav.step(open_grid(config),geo(config),target(config),1.)
    assert result['reason']=='initial_panorama'


def test_centroid_depth_uses_captured_camera_pose_and_expires(config,monkeypatch):
    from rgbnav.landmarks import LandmarkMemory
    mask=np.zeros((480,640),bool);mask[210:271,290:351]=True
    def accept(memory,detections,geometry,time_s):memory.last_seen=time_s;memory.last_mask=mask
    monkeypatch.setattr(LandmarkMemory,'update',accept)
    memory=BearingLandmark(config);geometry=geo(config,x=.2,yaw=.4)
    memory.update([],geometry,.5);memory.update([],geometry,1.)
    expected=(geometry.map_from_camera@np.array([0.,0.,1.,1.]))[:3]
    assert np.allclose(memory.fine_center(1.),expected)
    assert memory.visual_center_uv==[320.,240.]
    assert memory.fine_center(1.7) is None


def test_near_parking_point_does_not_flip_heading_cost(config):
    grid=open_grid(config);control=PredictiveController(config);checker=ArcChecker(grid)
    poses=np.array([[[-.01,0.,0.]],[[.01,0.,0.]]]);commands=np.zeros((2,1,2))
    costs=control.costs(grid,poses,commands,np.array([[0.,0.,0.]]),np.zeros(3),checker)
    assert costs[0]==pytest.approx(costs[1])


def test_small_reverse_correction_keeps_facing_target(config):
    grid=open_grid(config);control=PredictiveController(config)
    command,_=control.command(grid,np.array([.1,0.,0.]),np.array([[.1,0.,0.],[0.,0.,0.]]),np.zeros(3))
    assert command[0]<0. and abs(command[1])<.2
