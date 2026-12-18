"""Near-range geometry uses measured laser planes and associated fresh RGB."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from rgbnav.contracts import load_config
from rgbnav.geometry import base_from_camera
from rgbnav.front_targets import FrontLandmark
from rgbnav.laser_front import confirm_laser_front, laser_pose_quality,fit_laser_support_candidate
from rgbnav.v72_navigator import V72Navigator
from rgbnav.online_map import OnlineMap


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def geometry(config, plane_x=1.):
    rng=np.random.default_rng(20)
    points=np.column_stack((plane_x-.2+rng.normal(0.,.003,70),np.linspace(-.18,.18,70),np.zeros(70))).astype(np.float32)
    angles=np.linspace(-np.pi,np.pi,430)
    background=np.column_stack((3.*np.cos(angles),3.*np.sin(angles),np.zeros(430))).astype(np.float32)
    points=np.vstack((points,background))
    return SimpleNamespace(tracked=True,depth_m=np.full((480,640),np.nan,np.float32),
        map_from_base=np.eye(4),map_from_camera=base_from_camera(config['camera']),
        lidar_points=points,lidar_time_s=1.,
        lidar_diagnostics=dict(accepted=True,inliers=300,rmse_m=.008,condition=2.))


def front():
    return dict(center_xy=np.array([1.04,0.]),normal_xy=np.array([-1.,0.]),
        heading_rad=0.,geometry_ready=True,ready=False,last_seen_s=0.,
        observation_times_s=[0.],center_complete=True)


def test_laser_confirms_range_without_near_monocular_depth(config):
    confirmed=confirm_laser_front(front(),geometry(config),config,1.)
    assert confirmed is not None
    assert confirmed['center_xy'][0]==pytest.approx(1.,abs=.006)
    assert confirmed['center_xy'][1]==pytest.approx(0.,abs=.006)
    assert confirmed['laser_plane_points']>=10
    assert abs(confirmed['heading_rad'])<.02


def test_laser_cannot_snap_to_unassociated_remote_surface(config):
    assert confirm_laser_front(front(),geometry(config,plane_x=1.5),config,1.) is None


def test_candidate_range_fit_corrects_depth_bias_without_granting_arrival(config):
    seed={**front(),'center_xy':np.array([1.25,0.]),'geometry_ready':False}
    measured=fit_laser_support_candidate(seed,geometry(config),config,1.,normal_radius_m=.35)
    assert measured is not None and measured['center_xy'][0]==pytest.approx(1.,abs=.006)
    assert not measured['geometry_ready']
    assert confirm_laser_front(measured,geometry(config),config,1.) is None
    # The final verified contract retains its narrow association ROI.
    assert confirm_laser_front({**seed,'geometry_ready':True},geometry(config),config,1.) is None
    assert fit_laser_support_candidate(seed,geometry(config),config,1.3,normal_radius_m=.35) is None


def test_planning_axis_is_fitted_from_current_returns_before_parking(config):
    from rgbnav.v73_navigator import V73Navigator
    nav=V73Navigator(config)
    seed={**front(),'object_center_xy':np.array([1.3,0.]),'source':'observed_C1_support_edge_axis_intersection'}
    target=SimpleNamespace(visual_horizontal_complete=False)
    candidate=nav.refine_support_candidate(seed,target,geometry(config),1.)
    assert candidate['raw_C1_plane_refined']
    assert candidate['center_xy'][0]==pytest.approx(1.,abs=.006)
    assert candidate['planning_plane_time_s']==1. and candidate['planning_plane_points']>=10
    assert not nav.parking and not nav.terminal


def test_precision_requires_fresh_well_conditioned_laser_registration(config):
    g=geometry(config)
    assert laser_pose_quality(g,1.,config['axis_docking'])
    assert not laser_pose_quality(g,1.3,config['axis_docking'])
    g.lidar_diagnostics['condition']=30.
    assert not laser_pose_quality(g,1.,config['axis_docking'])
    g.lidar_diagnostics['condition']=2.
    g.lidar_diagnostics['inliers']=30
    assert not laser_pose_quality(g,1.,config['axis_docking'])
    g.lidar_diagnostics['inliers']=300;g.tracked=False
    assert not laser_pose_quality(g,1.,config['axis_docking'])


def test_fresh_visual_association_survives_invalid_near_depth_without_moving_3d_center(config):
    target=FrontLandmark(config)
    target.landmark=np.array([1.,0.,1.])
    target.confirmed_at=0.
    mask=np.zeros((480,640),bool);mask[50:430,250:390]=True
    target.update([dict(mask=mask,score=.95)],geometry(config),1.)
    assert target.last_seen<0. # No fabricated depth observation.
    assert target.visual_last_seen==1.
    assert target.accepted_for_station(1.)
    assert target.visual_match_kind=='projected_confirmed_landmark_RGB_only'
    assert target.center==pytest.approx([1.,0.,1.])
    assert target.front_pose(1.,provisional=True) is None


def test_visual_only_association_rejects_mask_away_from_confirmed_landmark(config):
    target=FrontLandmark(config);target.landmark=np.array([1.,0.,1.]);target.confirmed_at=0.
    mask=np.zeros((480,640),bool);mask[100:300,20:100]=True
    target.update([dict(mask=mask,score=.99)],geometry(config),1.)
    assert not target.accepted_for_station(1.)


def test_precision_margin_never_disables_collision_or_unknown_checks(config):
    nav=V72Navigator(config);g=OnlineMap(config);g.seen.fill(1.);g.log_odds.fill(-2.)
    nav.region_captured=True
    assert nav.command_checker(g).margin==g.motion_margin
    nav.precision_quality_good=True
    assert nav.command_checker(g).margin==pytest.approx(.025)
    g.log_odds[tuple(g.cells([0.,0.]))]=3.
    assert not nav.command_checker(g).batch_poses([[0.,0.,0.]]).all()
    g.log_odds.fill(-2.);g.seen.fill(0.)
    assert not nav.command_checker(g).batch_poses([[0.,0.,0.]]).all()


def test_laser_rgb_arrival_still_needs_two_fresh_poststop_confirmations(config):
    nav=V72Navigator(config)
    raw=SimpleNamespace(confirmed=lambda t:True,front_pose=lambda t:None)
    nav._raw_target=raw;nav.docking_standoff=.55;nav.observe_started=.9
    nav.laser_front={**front(), 'center_xy':np.array([1.,0.]),'ready':True,
        'range_sensor_time_s':1.3,'last_seen_s':1.3}
    nav.laser_confirmation_times={1.,1.3}
    nav.station_checks=[(1.,1)]
    assert not nav.arrival_ready(raw,np.array([.45,0.,0.]),1.3,None,0.)
    nav.station_checks.append((1.3,1))
    assert nav.arrival_ready(raw,np.array([.45,0.,0.]),1.3,None,0.)
    nav.laser_front['range_sensor_time_s']=1.
    assert not nav.arrival_ready(raw,np.array([.45,0.,0.]),1.3,None,0.)
