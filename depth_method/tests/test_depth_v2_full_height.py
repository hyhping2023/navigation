"""Whole-column evidence and measured obstacles between the former two slices."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker,MODEL_BOUNDS,clipped_endpoints
from rgbd_v2.policy import DepthV2Policy
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.diagnostics import export_layers
from rgbdnav.contracts import base_from_optical

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_full_height_v1.json'

def config():
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=8.
    old=c['camera'];sx=64/old['width'];sy=48/old['height'];k=np.array(old['K']);k[0]*=sx;k[1]*=sy
    old.update(width=64,height=48,K=k.tolist())
    return c

def fixture():
    c=config();g=FullHeightMap(c);g.time=1.;x=FullHeightChecker(g,c['development']['stage2_navigation']['depth_v2'])
    return c,g,x

def floor_and_wall(c):
    cam=c['camera'];v,u=np.indices((cam['height'],cam['width']));k=np.asarray(cam['K']);o=cam['pixel_center_offset']
    rays=np.stack(((u+o-k[0,2])/k[0,0],(v+o-k[1,2])/k[1,1],np.ones_like(u)),axis=-1)
    ext=base_from_optical(cam);rays=rays@ext[:3,:3].T;origin=ext[:3,3]
    f=np.divide(-origin[2],rays[:,:,2],out=np.full(v.shape,np.inf),where=abs(rays[:,:,2])>1e-12)
    # Wall within the camera's 2.88 m valid range; out-of-range returns prove nothing.
    w=np.divide(2.-origin[0],rays[:,:,0],out=np.full(v.shape,np.inf),where=abs(rays[:,:,0])>1e-12)
    return np.minimum(np.where(f>0,f,np.inf),np.where(w>0,w,np.inf)).astype(np.float32)

def frame(depth,t=1.,seq=0):return SimpleNamespace(depth_m=depth,time_s=t,sequence=seq)

def test_all_in_band_endpoints_retained_no_floor_lifting_or_plane_sampling():
    cam=dict(K=[[1,0,0],[0,1,0],[0,0,1]],pixel_center_offset=.5,depth_min_m=.01,depth_max_m=3.)
    depth=np.array([[.02,.04,.06,.18,.8,1.034,1.1,np.nan,0.]])
    p=clipped_endpoints(depth,cam,np.eye(4),MODEL_BOUNDS[:,2],3.)
    np.testing.assert_allclose(p[:,2],[.06,.18,.8,1.034])

def test_real_model_bounds_and_shared_policy_wiring():
    c=config();p=DepthV2Policy(c,'board')
    assert isinstance(p.grid,FullHeightMap) and isinstance(p.checker,FullHeightChecker)
    assert p.continuous_transit is not None and p.grid.occupied.shape[2]==1
    np.testing.assert_allclose(p.checker.body.boxes[0].size,MODEL_BOUNDS[1]-MODEL_BOUNDS[0])
    assert p.grid.band[0]>.04 and p.grid.band[1]==MODEL_BOUNDS[1,2]

def test_unknown_height_cannot_become_green_from_one_free_slice():
    _,g,x=fixture();g.height_free_at[:,:,0]=g.time;g.free_at[:,:,0]=g.height_free_at.min(2)
    assert not g.free_voxels().any() and not x.assess([0,0,0])['valid']

def test_fixed_certificate_requires_setup_and_never_moves_or_overrides_hit():
    c,g,x=fixture();x.anchor=np.zeros(3)
    assert not x.assess([0,0,0])['valid']
    x.v2['verified_start_certificate']=dict(verified=True,fixed_at_original_start=True,support_verified=True,radius_m=.5,z_bounds_m=[.02,1.15])
    g.revision+=1
    assert x.assess([0,0,0])['valid']
    assert not x.assess([1,0,0])['valid']
    ij=g.cells([.15,0]);g.occupied[ij[0],ij[1],0]=True;g.hit_z[tuple(ij)]=.18;g.revision+=1
    report=x.assess([0,0,0]);assert not report['valid'] and report['reason']=='full_height_measured_obstacle'
    assert .17<float(report['occupied_xyz'][0,2])<.19

def test_rectangular_full_cuboid_and_rotation_sweep():
    _,g,x=fixture();g.free_at[:]=g.time
    ij=g.cells([.39,.03]);g.occupied[ij[0],ij[1],0]=True;g.revision+=1
    assert x.assess([0,0,0])['valid'] and x.assess([0,0,np.pi/2])['valid']
    assert not x.motion([0,0,0],[0,.3],np.pi/2/.3)

def test_obstacle_at_upper_overhang_checks_full_horizontal_extent():
    _,g,x=fixture();g.free_at[:]=g.time
    ij=g.cells([.27,0]);g.occupied[ij[0],ij[1],0]=True;g.hit_z[tuple(ij)]=.8;g.revision+=1
    assert not x.assess([0,0,0])['valid']

def test_analytic_floor_and_wall_nominal_volume_proofs_and_raw_hits():
    c=config();g=FullHeightMap(c);depth=floor_and_wall(c);g.integrate(frame(depth),np.zeros(3))
    free,hit=g.layers()
    assert free.any() and hit.any()
    # Every green column consists entirely of currently proved subvolumes.
    assert np.all(g.time-g.height_free_at[free]<=120.)
    assert np.all(np.isfinite(g.hit_z[hit])) and np.min(g.hit_z[hit])>=MODEL_BOUNDS[0,2]
    # Every occupied cell lies at the actual wall, never on the floor in front.
    assert np.all(abs(g.xy(np.argwhere(hit))[:,0]-2.)<=g.resolution)
    arrays=FullHeightChecker(g,c['development']['stage2_navigation']['depth_v2']).export()
    assert 'single_free' in arrays and 'base_free' not in arrays

def test_invalid_depth_never_creates_evidence():
    c=config();g=FullHeightMap(c);g.integrate(frame(np.full((48,64),np.nan,np.float32)),np.zeros(3))
    assert not g.free_voxels().any() and not g.occupied.any()

def test_native_lease_revalidates_latest_single_map_and_evidence_expiry():
    _,g,x=fixture();g.free_at[:]=g.time
    assert x.certify_native_lease([0,0,0],[0,0],[.02,0])
    assert x.last_reason=='full_height_lease_and_brakes'
    ij=g.cells([.27,0]);g.occupied[ij[0],ij[1],0]=True;g.revision+=1
    assert not x.certify_native_lease([0,0,0],[0,0],[.02,0])
    g.occupied[:]=False;g.time=122.;g.revision+=1
    assert not x.assess([0,0,0])['valid']

def test_direct_connection_and_export_use_single_map_contract():
    c,g,x=fixture();g.free_at[:]=g.time
    route=RoutePlannerAdapter(c).route(x,[0,0,0],[.6,0,0])
    assert route['complete'] and route['route_method']=='v2_full_height_single_map_SE2'
    assert route['projected_column_veto']
    assert export_layers(x.layers)['single_free'].shape==(g.size,g.size)

def test_geometry_reset_drops_obstacles_and_all_vertical_free_evidence():
    _,g,x=fixture();g.free_at[:]=g.time;g.height_free_at[:]=g.time;g.hit_at[:]=g.time;g.occupied[:]=True
    g._reset_geometry()
    assert not g.occupied.any() and not np.isfinite(g.height_free_at).any() and not np.isfinite(g.hit_at).any()

def test_exact_height_bounds_cannot_silently_be_changed():
    from rgbd_v2.full_height_map import apply_contract
    c=config();c['development']['stage2_navigation']['depth_v2']['full_height_map']['body_bounds_m'][0][2]=.06
    with pytest.raises(ValueError):apply_contract(c)
