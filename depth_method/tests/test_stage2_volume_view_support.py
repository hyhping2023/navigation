"""Conservative prediction and current motion certification stay separate."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from femto_dev.stage2_nav3d import Nav3DPolicy,load_nav3d
from femto_dev.stage2_views3d import MeasuredReturnSupport
from rgbdnav.contracts import base_from_optical,transform
from test_stage2_guided_prefix import guided_controller


def model(dense):
    c=load_nav3d();m=c['mapping'];camera=c['camera'];extrinsic=base_from_optical(camera)
    if dense:
        x,y=np.meshgrid(np.arange(-.4,.401,.01),np.arange(-.4,.401,.01))
        optical=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,2.)))
    else:optical=np.array([[0.,0.,2.]])
    cloud=transform(optical,extrinsic)
    grid=SimpleNamespace(config=c,camera=camera,p=m,resolution=m['resolution_m'],z_resolution=m['z_resolution_m'],
        origin=np.array([-m['extent_m']]*2),z=np.arange(22),occupied=np.zeros((1,1,1),bool),
        free_at=np.full((1,1,1),-np.inf),cells=lambda xy:np.zeros((len(xy),2),int),
        inside=lambda cells:np.zeros(len(cells),bool))
    support=MeasuredReturnSupport.__new__(MeasuredReturnSupport)
    support.grid=grid;support.settings=c['development']['stage2_navigation']['views'];support.tree=cKDTree(cloud)
    point=transform(np.array([[0.,0.,.45]]),extrinsic)
    return support,point


def test_a_single_nearby_background_point_does_not_support_a_whole_blocker_box():
    support,point=model(False);visible=np.ones(1,bool)
    assert support.support(np.zeros(3),point,visible).tolist()==[True]
    assert support.volume_support(np.zeros(3),point,visible).tolist()==[False]


def test_a_measured_dense_patch_can_support_the_centre_and_all_corners():
    support,point=model(True)
    assert support.volume_support(np.zeros(3),point,np.ones(1,bool)).tolist()==[True]


def test_predicted_support_never_writes_free_or_occupied_evidence():
    support,point=model(True);old_free=support.grid.free_at.copy();old_occ=support.grid.occupied.copy()
    support.volume_support(np.zeros(3),point,np.ones(1,bool))
    assert np.array_equal(old_free,support.grid.free_at) and np.array_equal(old_occ,support.grid.occupied)


def test_frustum_rejection_or_absent_returns_cannot_be_promoted_to_support():
    support,point=model(True)
    assert not support.volume_support(np.zeros(3),point,np.zeros(1,bool)).any()
    support.tree=None
    assert not support.volume_support(np.zeros(3),point,np.ones(1,bool)).any()


def test_forward_goal_capture_keeps_a_prepared_curved_approach():
    p=Nav3DPolicy(load_nav3d(),'board');p.approach_corridor_prepared=True
    pose=np.array([-.075,-.068,.612]);goal=np.zeros(3)
    selected,prepared=p._target_approach_goal(pose,goal)
    d=p.approach_corridor_diagnostics
    assert prepared and np.array_equal(selected,goal)
    assert d['yaw_error_rad']>.6 and d['capture_bearing_error_rad']<.13
    assert d['forward_capture_candidate'] and not d['motion_authority']


def test_forward_capture_still_rejects_wrong_way_behind_and_cold_entry():
    for pose in [np.array([-.075,-.068,2.]),np.array([.1,0.,0.]),np.array([-.3,.25,0.])]:
        p=Nav3DPolicy(load_nav3d(),'board');p.approach_corridor_prepared=True
        assert not p._target_approach_goal(pose,np.zeros(3))[1]
    p=Nav3DPolicy(load_nav3d(),'board');p.approach_corridor_prepared=False
    assert not p._target_approach_goal(np.array([-.075,-.068,.612]),np.zeros(3))[1]


def test_legacy_normal_yaw_guard_is_still_available_with_its_explicit_mode():
    p=Nav3DPolicy(load_nav3d(),'board');p.approach_corridor_prepared=True
    p.settings['target_approach_corridor']['forward_capture']['keep_prepared_while_goal_forward']=False
    assert not p._target_approach_goal(np.array([-.075,-.068,.612]),np.zeros(3))[1]


def test_unconfirmed_support_task_preserves_proactive_evidence_collection_by_default(monkeypatch):
    p,long_queries,observations=guided_controller(monkeypatch,'semantic_support_approach')
    p.settings['proactive_views_only_for_unguided_exploration']=False
    command=p._travel(SimpleNamespace(time_s=1.),np.zeros(3),True)
    assert np.array_equal(command,[0.,0.])
    assert long_queries==[4.] and observations==['future_sweep_needs_observation']
