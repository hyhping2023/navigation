"""Two-plane behavior, independent geometry counterexamples, runtime wiring."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math
import numpy as np
import pytest

from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.plane_navigation import TwoPlaneMap, TwoPlaneChecker, plane_intersections, apply_contract
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.policy import DepthV2Policy

PROFILE = Path(__file__).resolve().parents[1]/'config/femto_depth_v2_two_plane_v1.json'


def fixture():
    c = load_nav3d(PROFILE); c['mapping']['extent_m'] = 4.
    g = TwoPlaneMap(c); g.time = 1.
    x = TwoPlaneChecker(g, c['development']['stage2_navigation']['depth_v2'])
    return c, g, x


def floor_camera():
    camera = dict(K=[[1.,0.,-.5],[0.,1.,.5],[0.,0.,1.]], pixel_center_offset=.5,
                  depth_min_m=.1, depth_max_m=3.)
    matrix = np.diag([1.,1.,-1.,1.]); matrix[2,3] = 1.
    return camera, matrix


def test_floor_does_not_project_up_and_ray_crossing_is_free():
    camera, matrix = floor_camera()
    for h, (free, hit) in zip([.13,.65], plane_intersections(np.array([[1.]]), camera, matrix, [.13,.65])):
        assert not len(hit)
        np.testing.assert_allclose(free, [[1-h,0,h]], atol=1e-12)


@pytest.mark.parametrize('depth',[0.,np.nan,np.inf,.05,4.])
def test_invalid_depth_does_not_create_free_or_obstacle(depth):
    camera, matrix = floor_camera()
    for free, hit in plane_intersections(np.array([[depth]]), camera, matrix, [.13,.65]):
        assert not len(free) and not len(hit)


def test_occluded_plane_is_not_free_and_endpoint_is_occupied():
    camera, matrix = floor_camera()
    lower, upper = plane_intersections(np.array([[.35]]), camera, matrix, [.13,.65])
    assert not len(lower[0]) and not len(lower[1])
    assert not len(upper[0])
    np.testing.assert_allclose(upper[1], [[.35,0,.65]])


def test_depth_discontinuity_does_not_make_surface_bridge():
    camera, matrix = floor_camera()
    free, hit = plane_intersections(np.array([[.2,1.]]), camera, matrix, [.65])[0]
    assert len(free) == 1 and len(hit) == 0


def test_two_plane_storage_and_full_height_fallback_absent():
    _, g, x = fixture()
    assert g.occupied.shape == (160,160,2)
    assert not hasattr(g,'height_slices') and not hasattr(x,'direct_cover')
    assert g.z.tolist() == [.13,.65]


def test_green_maps_alone_accept_both_footprints_and_unknown_does_not():
    _, g, x = fixture()
    assert not x.assess([0,0,0])['valid']
    g.free_at[:] = g.time; g.revision += 1
    assert x.assess([0,0,0])['valid']
    g.free_at[:,:,1] = -np.inf; g.revision += 1
    assert not x.assess([0,0,0])['valid']


@pytest.mark.parametrize('layer,point',[(0,[.27,0]),(1,[-.15,.24])])
def test_either_body_footprint_obstacle_vetoes_green_center(layer,point):
    _, g, x = fixture(); g.free_at[:] = g.time
    ij = g.cells(point); g.occupied[ij[0],ij[1],layer] = True; g.revision += 1
    assert x.assess([0,0,0])['reason'] == 'two_plane_measured_obstacle'


def test_base_plane_obstacle_outside_short_upper_body_is_layer_specific():
    _, g, x = fixture(); g.free_at[:] = g.time
    ij = g.cells([.27,0]); g.occupied[ij[0],ij[1],1] = True; g.revision += 1
    assert x.assess([0,0,0])['valid']
    g.occupied[ij[0],ij[1],0] = True; g.revision += 1
    assert not x.assess([0,0,0])['valid']


def test_rotation_sweep_rejects_obstacle_between_safe_end_poses():
    _, g, x = fixture(); g.free_at[:] = g.time
    ij = g.cells([.39,.03]); g.occupied[ij[0],ij[1],0] = True; g.revision += 1
    assert x.assess([0,0,0])['valid'] and x.assess([0,0,math.pi/2])['valid']
    assert not x.motion([0,0,0],[0,.3],math.pi/2/.3)


def test_current_map_update_invalidates_cached_free():
    _, g, x = fixture(); g.free_at[:] = g.time
    assert x.assess([0,0,0])['valid']
    ij = g.cells([0,0]); g.occupied[ij[0],ij[1],0] = True; g.revision += 1
    assert not x.assess([0,0,0])['valid']


def test_free_expires_and_future_motion_horizon_respected():
    _, g, x = fixture(); g.free_at[:] = g.time
    assert x.assess([0,0,0],evaluation_time_s=120.)['valid']
    assert not x.assess([0,0,0],evaluation_time_s=122.)['valid']


def test_fixed_start_does_not_fill_map_or_follow_robot():
    _, g, x = fixture(); x.anchor = np.zeros(3)
    assert x.assess([0,0,0])['valid']
    g.current_pose = np.array([1.,0,0])
    assert not x.assess([1,0,0])['valid']
    assert not g.free_voxels().any()


def test_startup_unknown_can_spin_and_measured_hit_still_blocks():
    c, g, x = fixture(); x.anchor = np.zeros(3); x.startup_rotation = True
    assert x.certify_native_lease(np.zeros(3),[0,0],[0,.6])
    assert not x.certify_native_lease(np.zeros(3),[0,0],[.06,0])
    ij = g.cells([.25,0]); g.occupied[ij[0],ij[1],0] = True; g.revision += 1
    assert not x.certify_native_lease(np.zeros(3),[0,0],[0,.6])


def test_two_plane_long_route_and_native_brakes_without_volume_backend():
    c, g, x = fixture(); g.free_at[:] = g.time
    route = RoutePlannerAdapter(c).route(x,[0,0,0],[1.,0,0],False)
    assert route['complete'] and route['progress_m'] > .95
    assert route['route_method'] == 'v2_two_plane_SE2'
    assert not route['full_body_3d_checked'] and not route['full_height_layered_queries']
    assert x.certify_native_lease([0,0,0],[.06,0],[.12,0])


def test_policy_wiring_and_startup_to_stage2_gate():
    c, _, _ = fixture(); policy = DepthV2Policy(c,'board')
    assert isinstance(policy.grid,TwoPlaneMap) and isinstance(policy.checker,TwoPlaneChecker)
    assert policy.bounded_scan is None and policy.departure_baseline is None
    policy.grid.time = 1.; policy.checker.anchor = np.zeros(3)
    assert policy._lease_safe(np.zeros(3),[0,0],[0,.6])
    policy.stage = 2
    assert policy._gate(np.zeros(3),[.06,0])
    assert not policy.checker.startup_rotation


def test_source_rebuild_replaces_old_plane_geometry():
    c, _, _ = fixture()
    class Slam:
        correction_revision=0
        anchor_id=0
        offset=np.zeros(3)
        def source_pose(self,anchor,pose): return pose+self.offset
    slam = Slam(); g = TwoPlaneMap(c,slam)
    depth = np.ones((512,512),np.float32)
    g.integrate(SimpleNamespace(depth_m=depth,time_s=1.,sequence=1),np.zeros(3))
    assert g.free_voxels().any()
    slam.correction_revision=1; slam.offset=np.array([.5,0,0])
    g.integrate(SimpleNamespace(depth_m=np.zeros_like(depth),time_s=2.,sequence=2),slam.offset)
    baseline = TwoPlaneMap(c)
    baseline.integrate(SimpleNamespace(depth_m=depth,time_s=1.,sequence=1),slam.offset)
    baseline.integrate(SimpleNamespace(depth_m=np.zeros_like(depth),time_s=2.,sequence=2),slam.offset)
    np.testing.assert_array_equal(g.free_voxels(),baseline.free_voxels())
    np.testing.assert_array_equal(g.occupied,baseline.occupied)
    assert g.geometry_epoch == 1 and g.rebuilt_this_frame


@pytest.mark.parametrize('change',[
    {'unknown_is_free':True},{'full_height_fallback':True},
    {'heights_m':[0.,.65]},{'heights_m':[.65,.13]}, {'green_cells_are_free':False}])
def test_contract_rejects_mislabeled_configuration(change):
    c, _, _ = fixture(); c['development']['stage2_navigation']['depth_v2']['two_plane'].update(change)
    with pytest.raises(ValueError): apply_contract(c)


def test_export_reports_planes_not_full_height_certificate():
    _, g, x = fixture(); g.free_at[:] = g.time
    from rgbd_v2.diagnostics import export_layers
    arrays = export_layers(x.layers)
    assert arrays['v2_green_cells_are_planning_free']
    assert not arrays['v2_full_padded_height_covered']
    assert arrays['base_height_m'] == .13 and arrays['upper_height_m'] == .65


@pytest.mark.parametrize('yaw',[0.,.4,-2.1])
def test_cached_pixels_match_direct_world_ray_intersections(yaw):
    c, _, _ = fixture(); g=TwoPlaneMap(c)
    from rgbdnav.contracts import base_from_optical,pose_matrix
    depth=np.full((512,512),1.6,np.float32)
    depth[100:150,80:140]=.7; depth[200:220,180:190]=np.nan
    pose=np.array([.113,-.073,yaw]); raw=depth.copy()
    g.integrate(SimpleNamespace(depth_m=depth,time_s=1.,sequence=1),pose)
    oracle=plane_intersections(raw,c['camera'],pose_matrix(pose)@base_from_optical(c['camera']),g.z)
    free=np.zeros_like(g.occupied); hit=np.zeros_like(free)
    for layer,(ff,hh) in enumerate(oracle):
        for points,target in [(ff,free),(hh,hit)]:
            ij=g.cells(points[:,:2]);ij=ij[g.inside(ij)]
            target[ij[:,0],ij[:,1],layer]=True
    np.testing.assert_array_equal(g.occupied,hit)
    np.testing.assert_array_equal(g.free_voxels(),free&~hit)


def test_small_projection_cache_eviction_recomputes_without_changing_map():
    c, _, _ = fixture(); g=TwoPlaneMap(c); g.plane_cache_limit=1
    depth=np.ones((512,512),np.float32)
    g.integrate(SimpleNamespace(depth_m=depth,time_s=1.,sequence=1),np.zeros(3))
    assert g.plane_cache_bytes==0 and not g.plane_source_cache
    assert g.free_voxels().any()
