"""Sensor-isolation, occlusion, frame and registration invariants for V7."""
from pathlib import Path
import socket
import threading
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.geometry import base_from_camera
from rgbnav.lidar_contracts import LidarGeometry,LidarObservation,base_points
from rgbnav.lidar_geometry import match_scan,transform_xy
from rgbnav.lidar_map import LidarMap
from rgbnav.server import serve_connection
from rgbnav.protocol import send_packet,receive_packet


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def geometry(config,cloud,depth=2.,time=0.,x=0.,yaw=0.):
    base=np.eye(4);base[:2,:2]=[[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]];base[0,3]=x
    return LidarGeometry(np.full((480,640),depth,np.float32),base@base_from_camera(config['camera']),base,
        True,100,'rgb_lidar_icp',np.asarray(cloud,np.float32),time,{'accepted':True})


def test_navigation_map_independent_of_rgb_depth(config):
    cloud=np.column_stack([np.full(60,2.),np.linspace(-1.,1.,60),np.zeros(60)])
    a,b=LidarMap(config),LidarMap(config)
    a.update(geometry(config,cloud,depth=.2),0.);b.update(geometry(config,cloud,depth=4.8),0.)
    for name in ['seen','log_odds','near_risk_at','live_guard_at']:
        assert np.array_equal(getattr(a,name),getattr(b,name))
    assert a.layers()[1][tuple(a.cells([2.2,0]))]
    assert not a.stats['rgb_depth_used_for_occupancy']


def test_self_return_cannot_clear_behind_robot(config):
    grid=LidarMap(config);grid.update(geometry(config,[[-.2,0,0]]),0.)
    assert grid.stats['laser_returns']==0 and grid.stats['self_returns_masked']==1
    assert not grid.layers()[0][tuple(grid.cells([-1.,0]))]


def test_wall_and_free_rays_use_sensor_extrinsic_and_estimated_pose(config):
    grid=LidarMap(config);grid.update(geometry(config,[[1.,0,0]],x=.5,yaw=np.pi/2),0.)
    assert grid.layers()[1][tuple(grid.cells([.5,1.2]))]
    assert grid.layers()[0][tuple(grid.cells([.5,.6]))]
    assert not grid.layers()[0][tuple(grid.cells([.5,1.6]))]


@pytest.mark.parametrize('scan_time',[None,-1.,.1])
def test_missing_stale_or_future_scan_rejected(scan_time):
    with pytest.raises(ValueError):
        LidarObservation(np.zeros((10,10,3),np.uint8),0.,lidar_points=np.zeros((500,3),np.float32),lidar_time_s=scan_time)


def test_causal_point_to_plane_recovers_known_se2_motion():
    t=np.linspace(-2.,2.,150)
    reference=np.vstack([np.column_stack([t,np.full_like(t,2.)]),np.column_stack([t,np.full_like(t,-2.)]),
        np.column_stack([np.full_like(t,2.),t]),np.column_stack([np.full_like(t,-2.),t])])
    truth=np.array([.17,-.11,.045]);c,s=np.cos(truth[2]),np.sin(truth[2])
    current=(reference-truth[:2])@np.array([[c,-s],[s,c]])
    result,info=match_scan(current,reference,truth+[.025,-.02,.01])
    assert info['accepted'] and np.linalg.norm(result-truth)<.005


def test_single_wall_scan_matching_is_rejected_as_degenerate():
    points=np.column_stack([np.linspace(-2,2,100),np.ones(100)])
    _,info=match_scan(points,points,np.zeros(3))
    assert not info['accepted'] and info['reason']=='degenerate_geometry'


def test_v7_protocol_rejects_privileged_pose_and_accepts_only_scan_fields(config):
    class Policy:
        def __init__(self):self.config=config
        def step(self,observation):
            assert isinstance(observation,LidarObservation)
            return {'accepted':True}
    a,b=socket.socketpair();thread=threading.Thread(target=serve_connection,args=(b,Policy()),daemon=True);thread.start()
    try:
        arrays={'rgb':np.zeros((10,10,3),np.uint8),'lidar_points':np.ones((100,3),np.float32)}
        meta={'op':'step','time_s':0.,'lidar_time_s':0.}
        send_packet(a,meta,{**arrays,'world_pose':np.eye(4)});result,_=receive_packet(a);assert 'error' in result
        send_packet(a,meta,arrays);result,_=receive_packet(a);assert result['accepted']
    finally:a.close();b.close();thread.join(timeout=1)


def test_native_typed_hit_callback_and_bounded_noise(config):
    from types import SimpleNamespace
    from rgbnav.isaac_lidar import C1Simulator
    class Array:
        def __init__(self,value):self.value=np.asarray(value)
        def numpy(self):return self.value
    class Robot:
        def get_world_poses(self):return Array([[0,0,0]]),Array([[1,0,0,0]])
    class Query:
        def raycast_all(self,origin,direction,maximum,callback):
            callback(SimpleNamespace(collision='/World/Robot/Visual',distance=.01))
            callback(SimpleNamespace(collision='/World/Kitchen/Wall',distance=1.))
    simulator=C1Simulator.__new__(C1Simulator)
    simulator.config=config;simulator.settings=config['lidar'];simulator.base_path='/World/Robot/DemoPhysics/Base'
    simulator.query=Query();simulator.angles=np.arange(500)*2*np.pi/500
    simulator.self_ranges=np.full(500,np.inf);simulator.directions=np.column_stack([np.cos(simulator.angles),np.sin(simulator.angles),np.zeros(500)])
    simulator.translation=np.array([.2,0,.31]);simulator.random=np.random.default_rng(1);simulator.sequence=0
    points,data=simulator.capture(Robot(),0.)
    assert np.max(abs(np.linalg.norm(points,axis=1)-1.))<=.03001
    assert (data['kind']==1).all() and points.shape==(500,3)
