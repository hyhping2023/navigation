"""Depth-free target geometry and identity tests, staged outside frozen runtime."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from rgbnav.laser_bearing_targets import LaserBearingLandmark,bearing_intersection
from rgbnav.contracts import load_config
from rgbnav.geometry import base_from_camera,camera_intrinsics
from rgbnav.visual_tracking import associated_visual_tracks


def config():return load_config(Path(__file__).resolve().parents[1]/'config/method_r16_final.json')


def view(c,y,t,*,point=(2.,.35,.9),scan=True):
    base=np.eye(4);base[1,3]=y;camera=base@base_from_camera(c['camera']);K=camera_intrinsics(c['camera'])
    optical=camera[:3,:3].T@(np.asarray(point)-camera[:3,3]);uv=K@optical;u,v=np.round(uv[:2]/uv[2]).astype(int)
    mask=np.zeros((480,640),bool);mask[max(4,v-20):min(476,v+21),max(4,u-20):min(636,u+21)]=True
    offset=np.asarray(c['lidar']['base_from_lidar_translation_m'])
    points=np.column_stack((np.full(200,1.5-offset[0]),np.linspace(-1.,1.,200)-y-offset[1],np.zeros(200)))
    class NoDepth:
        @property
        def depth_m(self):raise AssertionError('RGB depth must not be read')
    geometry=NoDepth();geometry.tracked=True;geometry.map_from_base=base;geometry.map_from_camera=camera
    geometry.lidar_points=points.astype(np.float32) if scan else np.zeros((0,3),np.float32)
    geometry.lidar_time_s=t
    return geometry,dict(mask=mask,score=.95,category='toaster',front_regions=[])


def test_independent_rays_recover_object_behind_the_scan_height_support():
    c=config();target=LaserBearingLandmark(c)
    for y,t in [(0.,0.),(.2,.5),(.4,1.)]:
        g,d=view(c,y,t);target.update([d],g,t)
    assert target.confirmed(1.) and target.position_kind=='RGB_bearings_with_laser_localization'
    assert target.center[:2]==pytest.approx([2.,.35],abs=.025)
    assert target.bearing_geometry['baseline_m']>=.39
    assert target.front_pose(1.) is None  # No fabricated RGB-depth facade.


def test_stationary_repeated_masks_do_not_claim_triangulated_range():
    c=config();target=LaserBearingLandmark(c)
    for t in (0.,.5,1.):
        g,d=view(c,0.,t);target.update([d],g,t)
    assert target.confirmed(1.) and target.bearing_geometry is None
    assert target.position_kind=='C1_support_range_hypothesis'
    assert target.center[0]<1.6 and target.pursuit(1.)['support_range_is_not_object_depth']


def test_empty_scan_still_provides_a_bearing_only_search_hint():
    c=config();target=LaserBearingLandmark(c);g,d=view(c,0.,0.,scan=False)
    target.update([d],g,0.)
    assert not target.confirmed(0.)
    assert target.pursuit(0.) is not None and not target.pursuit(0.)['metric_position']


def test_first_independent_range_replaces_a_far_foreground_support_hypothesis():
    c=config();target=LaserBearingLandmark(c)
    for y,t in ((0.,0.),(0.,.5),(0.,1.),(.2,1.5),(.4,2.),(.6,2.5)):
        g,d=view(c,y,t,point=(3.5,.35,.9));target.update([d],g,t)
        if t==1.:assert target.confirmed(t) and target.center[0]<1.6
    assert target.object_position_verified
    assert target.center[:2]==pytest.approx([3.5,.35],abs=.04)
    assert target.diagnostics(2.5)['last_fused_observation_s']==2.5
    # C1 still sees the unrelated foreground surface at1.5m. It must not
    # become the support plane for the verified farther appliance.
    assert target.support_front(g,2.5) is None


def test_unconfirmed_intersection_does_not_claim_an_installed_metric_landmark():
    c=config();target=LaserBearingLandmark(c)
    for y,t in ((0.,0.),(.2,.1),(.4,.2)):
        g,d=view(c,y,t);target.update([d],g,t)
    assert not target.confirmed(.2) and not target.object_position_verified
    assert target.bearing_geometry is None


def test_later_view_without_parallax_preserves_installed_range_provenance():
    c=config();target=LaserBearingLandmark(c)
    for y,t in ((0.,0.),(.2,.5),(.4,1.)):
        g,d=view(c,y,t);target.update([d],g,t)
    assert target.object_position_verified
    g,d=view(c,.4,32.)
    target.update([d],g,32.)
    assert target.object_position_verified and target.bearing_geometry is not None


def test_current_visual_track_cannot_change_landmark_or_semantic_seed():
    c=config();target=LaserBearingLandmark(c)
    for t in (0.,.5,1.):
        g,d=view(c,0.,t);target.update([d],g,t)
    old=target.center.copy();seed=target.semantic_mask.copy();g,d=view(c,0.,1.3)
    hint=dict(confirmed_seed=True,support_mask=d['mask'],semantic_source_time_s=1.,maximum_seed_age_s=60.)
    track=associated_visual_tracks([dict(mask=d['mask'],score=.95)],hint,'toaster',allow_extent_growth=True)[0]
    target.update([track],g,1.3)
    assert target.accepted_for_station(1.3) and target.visual_last_seen==1.3 and target.last_seen==1.
    assert np.array_equal(target.center,old) and np.array_equal(target.semantic_mask,seed)
    assert target.semantic_source_time==1.


@pytest.mark.parametrize('kind',['parallel','behind_camera','small_baseline'])
def test_bad_bearing_geometry_cannot_create_a_range_measurement(kind):
    origins=np.array([[0.,0.],[0.,.2],[0.,.4]])
    point=np.array([2.,.3]);rays=point-origins;rays/=np.linalg.norm(rays,axis=1)[:,None]
    if kind=='parallel':rays[:]=[1.,0.]
    if kind=='behind_camera':rays=-rays
    if kind=='small_baseline':origins*=.01
    assert bearing_intersection([dict(origin=o,direction=d) for o,d in zip(origins,rays)]) is None
