import copy,sys
from pathlib import Path
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.basin_front_track import BasinFrontTrack,front_extent_center
from test_v4_target_centered import setup_track
from test_v4_basin_observation import bootstrap,send


def cloud():
    y,z=np.meshgrid(np.linspace(-.4,.4,81),np.linspace(.5,.8,31))
    return np.column_stack((np.ones(y.size),y.ravel(),z.ravel()))


def model():return dict(normal=np.array([-1.,0.,0.]),point=np.array([1.,.15,.65]))


def test_plane_extent_recovers_center_despite_asymmetric_density():
    points=cloud();points=np.vstack((points,np.tile([1.,.35,.65],(400,1))))
    fit=front_extent_center(points,cloud(),model(),.01,20,.2)
    assert abs(fit['point'][1])<.02 and fit['span_m']>.7


def test_background_and_coplanar_feet_cannot_extend_observed_wall():
    points=cloud();extra=np.vstack((np.tile([3.,2.,.65],(100,1)),np.tile([1.,2.,.1],(100,1))))
    a=front_extent_center(points,points,model(),.01,20,.2)
    b=front_extent_center(np.vstack((points,extra)),points,model(),.01,20,.2)
    np.testing.assert_array_equal(a['point'],b['point'])


def test_insufficient_measured_plane_support_has_no_reference():
    assert front_extent_center(cloud()[:10],cloud()[:10],model(),.01,20,.2) is None


def test_narrow_surface_does_not_invent_whole_basin_extent():
    points=cloud();points=points[np.abs(points[:,1])<.05]
    assert front_extent_center(points,points,model(),.01,20,.2) is None


@pytest.fixture
def track(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    import rgbd_v4.basin_front_policy as m
    config=load_nav3d(Path(m.__file__).parents[1]/'config/femto_depth_v4_target_centered_v34.json')
    old,f,mask=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    t=BasinFrontTrack(config,'sink',old.adapter,old.odometry);bootstrap(t,f,mask)
    source=dict(anchor=0,pose=np.zeros(3),points=cloud(),sequence=15,time_s=1.5)
    t.whole_mask_surface=dict(points=cloud(),sequence=15,time_s=1.5)
    return t,f,mask,source


def test_reference_requires_same_actual_mask_and_geometry_source(track):
    t,f,mask,source=track;source['sequence']=14
    assert t.install_front_reference(model(),source) is None and t.front_reference is None


def test_installed_reference_keeps_actual_source_after_new_complete_view(track):
    t,f,mask,source=track;r=t.install_front_reference(model(),source);point=t.center().copy()
    assert r is not None and r['source_sequence']==15 and r['source_time_s']==1.5
    t.view_refresh_allowed_since_s=None;send(t,f,mask,30,3.)
    live=t.live(np.zeros(3),3.)
    assert live['valid'] and live['source_sequence']==15 and live['source_age_s']==1.5
    assert live['identity_source_sequence']==30 and live['identity_age_s']==0.
    np.testing.assert_array_equal(t.center(),point)
    assert t.aim_fix['sequence']==30 and not live['geometry_timestamp_restamped']


def test_reference_does_not_remove_identity_freshness_requirement(track):
    t,f,mask,source=track;t.install_front_reference(model(),source)
    assert not t.live(np.zeros(3),3.)['valid']


def test_graph_pose_correction_moves_reference_without_new_measurement(track):
    t,f,mask,source=track;t.install_front_reference(model(),source);before=t.center().copy()
    t.odometry.source_pose=lambda *a:np.array([.2,-.1,0.])
    np.testing.assert_allclose(t.center()-before,[.2,-.1,0.],atol=1e-12)
    assert t.front_reference['time_s']==1.5
