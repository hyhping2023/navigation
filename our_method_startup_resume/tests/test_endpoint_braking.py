from pathlib import Path
import numpy as np
from rgbnav.contracts import load_config
from rgbnav.lidar_map import LidarMap
from rgbnav.forward_controller import ForwardRouteController
from rgbnav.forward_controller import distance_to_stop


def config():return load_config(Path(__file__).resolve().parents[1]/'config/method_r16_final.json')


def run(controller):
    grid=LidarMap(controller.config);grid.seen.fill(1.);grid.log_odds.fill(-2.)
    path=np.array([[0.,0.,0.],[1.,0.,0.],[1.,0.,np.pi/2]])
    pose=np.array([0.,0.,0.]);velocity=0.
    for _ in range(200):
        command,info=controller.command(grid,pose,path,path[-1])
        if info['reason']=='forward_route_rotate_before_driving':return pose,velocity
        for _ in range(12):
            following=velocity+np.clip(command[0]-velocity,-.6/120,.6/120)
            pose[0]+=(velocity+following)*.5/120;velocity=following
    raise AssertionError('Must reach the route turn')


def test_rotation_handoff_has_room_to_brake_with_observation_latency():
    cfg=config();old=config();old['continuous_docking']['endpoint_braking']=False
    old_pose,old_velocity=run(ForwardRouteController(old))
    pose,velocity=run(ForwardRouteController(cfg))
    old_stop=old_velocity*.1+old_velocity**2/1.2
    stop=velocity*.1+velocity**2/1.2
    assert old_stop>.10
    assert stop<.025 and abs(pose[0]-1.)<.03


def test_path_arclength_to_first_turn_is_used_instead_of_nearby_loop_endpoint():
    path=np.array([[0.,0.,0.],[1.,0.,0.],[1.,0.,np.pi/2],[1.,1.,np.pi/2],[.05,0.,0.]])
    distance,stop=distance_to_stop(path,np.zeros(3),0,parking=False)
    assert distance==1. and stop


def test_rolling_prefix_without_turn_keeps_cruise_speed():
    cfg=config();controller=ForwardRouteController(cfg);grid=LidarMap(cfg)
    command,info=controller.command(grid,np.zeros(3),[[0.,0.,0.],[.2,0.,0.]])
    assert command[0]==cfg['execution']['linear_speed_m_s']
    assert not info.get('endpoint_braking_regulated',False)
