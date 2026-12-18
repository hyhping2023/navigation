"""Current measured view constraints must not be replaced by old map features."""
from types import SimpleNamespace
import numpy as np
from femto_dev.navigation import NativeAdapter
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from femto_dev.stage2_live_view import CurrentFrameView
from test_stage2_nav3d import rotation_view_policy
from test_stage2_actual_gain import view_with_context


def measured_model(corner=True,pose=None,features=None):
    c=load_nav3d();adapter=NativeAdapter(c)
    y,z=np.meshgrid(np.linspace(-.8,.8,25),np.linspace(.4,1.2,15))
    cloud=np.column_stack((np.full(y.size,2.),y.ravel(),z.ravel()))
    normals=np.tile([-1.,0.,0.],(len(cloud),1))
    if corner:
        x,z=np.meshgrid(np.linspace(.6,1.8,25),np.linspace(.4,1.2,15))
        other=np.column_stack((x.ravel(),np.full(x.size,1.),z.ravel()))
        cloud=np.vstack((cloud,other));normals=np.vstack((normals,np.tile([0.,-1.,0.],(len(other),1))))
    return CurrentFrameView(SimpleNamespace(camera=c['camera'],config=c),adapter,
        c['development']['stage2_navigation']['localization_views'],np.zeros(3) if pose is None else pose,
        cloud,normals,np.empty((0,3)) if features is None else features,7,.7)


def test_single_measured_wall_cannot_supply_full_planar_localization():
    m=measured_model(False);report=m.assess(np.zeros(3))
    assert report['current_depth_samples']>=80 and report['support']==0.


def test_measured_corner_has_full_rank_without_any_historical_features():
    m=measured_model();assert m.path_support(np.zeros(3),[([0.,.25],.4)])>=.6


def test_live_constraints_are_invariant_to_a_global_graph_coordinate_change():
    a=measured_model();q=np.array([1.3,-.4,.6]);b=measured_model(pose=q)
    assert np.isclose(a.path_support(np.zeros(3),[([.025,.12],.4)]),b.path_support(q,[([.025,.12],.4)]))


def test_feature_projection_requires_both_native_depth_and_RGB_overlap():
    m=measured_model(False,features=np.tile([2.,2.,.8],(100,1)))
    _,depth=m._visible(m.features,np.zeros(3));_,rgb=m._visible(m.features,np.zeros(3),features=True)
    assert depth.all() and not rgb.any() and m.assess(np.zeros(3))['current_RGBD_features']==0


def test_live_prediction_never_extrapolates_current_measurements_over_the_full_turn(monkeypatch):
    m=measured_model();poses=[]
    monkeypatch.setattr(m,'assess',lambda q:poses.append(np.asarray(q).copy()) or dict(support=1.))
    assert m.path_support(np.zeros(3),[([0.,.25],10.)])==1.
    assert max(abs(q[2]) for q in poses)<=.1000001 and m.last_assessment['horizon_s']==.4


def test_live_capture_rejects_an_old_or_future_native_frame():
    m=measured_model();g=m.grid;g.time=2.
    for stamp in [1.,3.]:
        slam=SimpleNamespace(native_frame=SimpleNamespace(time_s=stamp),aligned_depth_current=np.ones((512,512)))
        assert CurrentFrameView.capture(g,slam,m.adapter,m.settings) is None


def test_queries_preserve_original_source_time_and_raw_measured_arrays():
    m=measured_model();cloud=m.cloud.copy();normals=m.normals.copy()
    m.path_support(np.zeros(3),[([.025,.1],.4)])
    assert m.time_s==.7 and m.sequence==7 and np.array_equal(cloud,m.cloud) and np.array_equal(normals,m.normals)
    assert m.last_assessment['current_frame_only'] and not m.last_assessment['free_space_authority']


def test_current_frame_guard_cannot_be_overridden_by_a_confirmed_goal(monkeypatch):
    p=Nav3DPolicy(load_nav3d(),'board');p.stage=2
    monkeypatch.setattr(p,'_current_frame_view',lambda:SimpleNamespace(path_support=lambda *a:.1,last_assessment=dict(minimum_support=.1)))
    assert not p._guard_current_frame_view(SimpleNamespace(time_s=1.,sequence=10),np.zeros(3),np.array([.025,0.])).any()
    assert p.status=='nav3d_brake_before_current_frame_localization_gap'


def test_aborted_observation_keeps_elapsed_budget_and_requests_a_lateral_baseline(monkeypatch):
    p=view_with_context()
    p.settings['localization_views']['current_frame_horizon']=dict(enabled=True,duration_s=.4,sample_interval_s=.1)
    monkeypatch.setattr(p,'_current_frame_view',lambda:SimpleNamespace(path_support=lambda *a:0.,last_assessment=dict(minimum_support=0.)))
    p.stage=2
    assert not p._guard_current_frame_view(SimpleNamespace(time_s=.5,sequence=5),np.zeros(3),np.array([0.,-.25])).any()
    assert p.view is None and p.view_total_s==.5 and p.require_lateral_baseline


def test_archived_disabled_settings_retain_their_own_behavior(monkeypatch):
    p=rotation_view_policy();p.stage=2
    monkeypatch.setattr(p,'_current_frame_view',lambda:(_ for _ in ()).throw(AssertionError('Unregistered live guard')))
    command=np.array([.025,0.]);assert np.array_equal(p._guard_current_frame_view(SimpleNamespace(),np.zeros(3),command),command)
