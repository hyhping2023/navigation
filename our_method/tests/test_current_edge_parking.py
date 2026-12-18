"""A final stop certificate cannot bypass braking, turns or target geometry."""
import math
from types import SimpleNamespace
import numpy as np
import pytest

from rgbnav.edge_parking import current_edge_parking
from rgbnav.practical_navigator import PracticalNavigator
from test_edge_alignment import config,front,target
from test_practical_motion import free_grid


def fixture():
    c=config();grid=free_grid(c);nav=PracticalNavigator(c);nav.precision_quality_good=True
    nav.actuator_time=0.;nav.actuator_velocity=np.zeros(2)
    pose=np.array([.45,0.,1.]);f=front(0.,edge_alignment_confirmed=True)
    return c,grid,nav,pose,target(),f


def test_current_pose_can_reserve_braking_and_rotation_without_another_travel_path():
    c,g,n,p,obj,f=fixture();cert=current_edge_parking(n,g,p,obj,0.,f)
    assert cert is not None and cert['full_braking_checked'] and cert['full_final_turn_checked']
    assert cert['goal'][:2]==pytest.approx(p[:2]) and cert['goal'][2]==0.
    assert cert['edge_source_time_s']==0. and n.practical_replans==0


def test_capture_uses_predicted_braking_endpoint_instead_of_moving_observation_pose():
    c,g,n,p,obj,f=fixture();p[2]=0.;n.actuator_velocity=np.array([.2,0.])
    cert=current_edge_parking(n,g,p,obj,0.,f)
    assert cert is not None and p[0]<cert['goal'][0]<p[0]+.06


def test_current_laser_obstacle_cannot_be_overridden_by_nearby_target():
    c,g,n,p,obj,f=fixture();g.log_odds[tuple(g.cells(p[:2]))]=4.
    assert current_edge_parking(n,g,p,obj,0.,f) is None


def test_free_current_pose_is_insufficient_when_final_turn_hits_an_obstacle():
    from rgbnav.clearance_recovery import RecoveryChecker
    c,g,n,p,obj,f=fixture();p[2]=math.pi/2
    g.log_odds[tuple(g.cells(p[:2]+np.array([.35,0.])))] =4.
    assert RecoveryChecker(g).batch_poses([p],require_known=True).all()
    assert current_edge_parking(n,g,p,obj,0.,f) is None


@pytest.mark.parametrize('change',['unverified','expired','future','depth_floor','off_axis'])
def test_geometry_or_range_uncertainty_still_rejects_an_incompatible_stop(change):
    c,g,n,p,obj,f=fixture()
    if change=='unverified':obj.object_position_verified=False
    if change=='expired':f['range_sensor_time_s']=-10.
    if change=='future':f['range_sensor_time_s']=1.
    if change=='depth_floor':n.depth_guard_floor=.8
    if change=='off_axis':p[1]=.1
    assert current_edge_parking(n,g,p,obj,0.,f) is None
