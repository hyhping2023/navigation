"""Pure-C1 geometry, target bearings and controller integration without depth."""
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.geometry import create_geometry,base_from_camera
from rgbnav.lidar_contracts import LidarObservation
from rgbnav.laser_only_geometry import LaserOnlyGeometry
from rgbnav.laser_bearing_targets import LaserBearingLandmark
from rgbnav.continuous_policy import ContinuousPolicy
from rgbnav.practical_navigator import PracticalNavigator
from rgbnav.visual_tracking import associated_visual_tracks


def config():return load_config(Path(__file__).parents[1]/'config/method_r16_final.json')


def cloud(pose=(0.,0.,0.)):
    line=np.linspace(-2.,2.,150)
    world=np.vstack((np.column_stack((line,np.full_like(line,2.))),np.column_stack((line,np.full_like(line,-2.))),
        np.column_stack((np.full_like(line,2.),line)),np.column_stack((np.full_like(line,-2.),line))))
    cs,sn=np.cos(pose[2]),np.sin(pose[2]);local=(world-np.asarray(pose)[:2])@np.array([[cs,-sn],[sn,cs]])
    mount=np.asarray(config()['lidar']['base_from_lidar_translation_m'])
    return np.column_stack((local-mount[:2],np.zeros(len(local)))).astype(np.float32)


def test_scan_estimator_never_reads_rgb_and_recovers_relative_motion():
    c=config();geometry=LaserOnlyGeometry(c)
    class Scan:
        @property
        def rgb(self):raise AssertionError('RGB must not be read by laser pose estimation')
    for tick in range(5):
        pose=np.array([.025*tick,-.012*tick,.015*tick]);scan=Scan()
        scan.time_s=scan.lidar_time_s=tick*.1;scan.lidar_points=cloud(pose)
        result=geometry.step(scan)
        actual=np.r_[result.map_from_base[:2,3],np.arctan2(result.map_from_base[1,0],result.map_from_base[0,0])]
        assert result.tracked and actual==pytest.approx(pose,abs=.008)
        assert result.source=='laser_icp' and not np.isfinite(result.depth_m).any()


def test_geometry_factory_does_not_construct_a_depth_model(monkeypatch):
    def forbidden(*args):raise AssertionError('Depth constructor must not run')
    monkeypatch.setattr('rgbnav.geometry.create_depth',forbidden)
    result=create_geometry(config(),'cpu')
    assert isinstance(result,LaserOnlyGeometry) and result.depth_model is None


def test_degenerate_single_wall_does_not_advance_the_pose():
    geometry=LaserOnlyGeometry(config());points=np.column_stack((np.full(200,1.8),np.linspace(-2.,2.,200),np.zeros(200))).astype(np.float32)
    geometry.step(SimpleNamespace(time_s=0.,lidar_time_s=0.,lidar_points=points))
    result=geometry.step(SimpleNamespace(time_s=.1,lidar_time_s=.1,lidar_points=points))
    assert not result.tracked and np.array_equal(result.map_from_base,np.eye(4))


def test_public_policy_uses_laser_target_memory_and_serializes_without_rgb_depth():
    class Detector:
        def detect(self,rgb,category):return []
    class Semantics:
        def score(self,rgb,category):return np.array([.1,.1,.1])
    c=config();c['curvature']['async_target_updates']=False
    policy=ContinuousPolicy(c,create_geometry(c,'cpu'),Detector(),Semantics())
    ready=policy.reset('microwave')
    assert isinstance(policy.target,LaserBearingLandmark) and policy.front_tracker is None
    for stamp in (0.,.1):
        result=policy.step(LidarObservation(np.zeros((480,640,3),np.uint8),stamp,
            lidar_points=cloud(),lidar_time_s=stamp))
        assert result['geometry_source']=='laser_icp' and result['rgb_depth_estimation_enabled'] is True  # Target-only depth is enabled in R16.
        assert not result['mapping_state']['rgb_depth_used_for_occupancy']
        assert result['command_lease']['epoch']==ready['command_epoch']
        json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('field',['rgb_height_guard','metric_front'])
def test_laser_only_config_cannot_silently_enable_rgb_depth_consumers(tmp_path,field):
    c=config();c[field]['enabled']=True;file=tmp_path/'invalid.json';file.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='Laser-only'):load_config(file)


def test_current_c1_jitter_does_not_replace_a_complete_travel_route(monkeypatch):
    c=config();nav=PracticalNavigator(c);nav.precision_quality_good=True
    def forbidden(*args,**kwargs):raise AssertionError('Legacy RGB-depth front/station logic must not run')
    monkeypatch.setattr(nav,'prepare_support_front',forbidden);monkeypatch.setattr(nav,'update_axis',forbidden)
    base=dict(center_xy=np.array([1.,0.]),normal_xy=np.array([-1.,0.]),heading_rad=0.,
        geometry_ready=True,center_complete=True,ready=True,range_sensor_time_s=0.,last_seen_s=0.)
    target=SimpleNamespace(confirmed=lambda t:True,object_position_verified=True,support_front=lambda geometry,t:dict(copy.deepcopy(base),range_sensor_time_s=t))
    nav.refresh_geometry(None,None,target,0.)
    nav.goal=np.array([.5,0.,0.]);nav.parking=True;nav.practical_phase='travel'
    for stamp,offset in [(.1,.008),(.2,-.008),(.3,.01)]:
        base['center_xy']=np.array([1.+offset,0.]);nav.refresh_geometry(None,None,target,stamp)
    assert nav.goal==pytest.approx([.5,0.,0.]) and nav.practical_geometry_replans==0
    assert nav.latest_geometry['range_sensor_time_s']==.3


def test_partial_visual_track_cannot_move_the_laser_support_middle():
    from test_laser_bearings import view
    c=config();target=LaserBearingLandmark(c)
    for stamp in (0.,.5,1.):
        g,d=view(c,0.,stamp);target.update([d],g,stamp)
    first=target.support_front(g,1.)
    g,d=view(c,0.,1.3);target.support_front(g,1.3)
    partial=d['mask'].copy();_,u=np.nonzero(partial);partial[:,int(u.mean()):]=False
    hint=dict(confirmed_seed=True,support_mask=d['mask'],semantic_source_time_s=1.,maximum_seed_age_s=60.)
    track=associated_visual_tracks([dict(mask=partial,score=.95)],hint,'toaster',allow_extent_growth=True)[0]
    target.update([track],g,1.3);second=target.support_front(g,1.3)
    assert first is not None and second is not None
    assert second['center_xy']==pytest.approx(first['center_xy'],abs=1e-8)
    assert target.semantic_source_time==1. and target.visual_last_seen==1.3




def test_failed_clearance_probes_have_a_finite_budget(monkeypatch):
    from test_practical_motion import geometry,free_grid
    c=config();grid=free_grid(c);nav=PracticalNavigator(c);nav.scan_complete=True
    nav.practical_phase='travel';nav.station_phase='travel';pose=np.zeros(3);calls=[]
    target=SimpleNamespace(center=None,confirmed=lambda t:False,pursuit=lambda t:None)
    monkeypatch.setattr(nav,'refresh_geometry',lambda *args:None)
    monkeypatch.setattr(nav,'plan_practical',lambda *args:None)
    monkeypatch.setattr(nav.clearance_recovery,'plan',lambda *args:calls.append(args[-1]) or False)
    for tick in range(100):
        t=tick*.1;result=nav.step(grid,geometry(c,pose,t),target,t)
        if result.get('failure'):break
    assert result['failure']=='docking_route_blocked' and len(calls)==2
    assert nav.practical_recovery_probes==2
