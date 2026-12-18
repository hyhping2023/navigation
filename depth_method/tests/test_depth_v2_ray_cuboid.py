"""Independent ray/box geometry, precedence, causal cache and navigation tests."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.full_height_map import FullHeightMap,FullHeightChecker,MODEL_BOUNDS
from rgbd_v2.ray_cuboid import raster_segments,project,FREE_RULE,clip_segments
from rgbd_v2.policy import DepthV2Policy
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from test_depth_v2_full_height import floor_and_wall,frame

PROFILE=Path(__file__).resolve().parents[1]/'config/femto_depth_v2_full_height_ray_v2.json'

def config():
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=8.
    cam=c['camera'];k=np.asarray(cam['K']);k[0]*=64/cam['width'];k[1]*=48/cam['height']
    cam.update(width=64,height=48,K=k.tolist());return c

def oracle(a,b,size):
    """Independent scalar slab test, half-open cell ownership on parallel axes."""
    result=set()
    for i in range(size):
        for j in range(size):
            lo,hi=0.,1.
            for axis,cell in enumerate((i,j)):
                delta=b[axis]-a[axis]
                if delta==0.:
                    if not cell<=a[axis]<cell+1:hi=-1.
                else:
                    x=(cell-a[axis])/delta;y=(cell+1-a[axis])/delta
                    lo=max(lo,min(x,y));hi=min(hi,max(x,y))
            if hi>lo:result.add(i*size+j)
    return result

@pytest.mark.parametrize('seed',[0,1,2,3])
def test_exact_raster_matches_independent_slab_oracle(seed):
    rng=np.random.default_rng(seed);a=rng.uniform(-2,10,(30,2));b=rng.uniform(-2,10,(30,2))
    expected=set().union(*(oracle(x,y,8) for x,y in zip(a,b)))
    assert set(raster_segments(a,b,[0,0],1.,8))==expected
    assert set(raster_segments(a,b,[0,0],1.,8,accelerated=False))==expected
    for x,y in zip(a,b):
        assert set(raster_segments([x],[y],[0,0],1.,8))==oracle(x,y,8)
        assert set(raster_segments([x],[y],[0,0],1.,8,accelerated=False))==oracle(x,y,8)

@pytest.mark.parametrize('a,b',[
    ([0.,0.],[7.,7.]),([7.,7.],[0.,0.]),([2.,2.],[2.,7.]),
    ([2.,2.],[7.,2.]),([2.,2.],[2.,2.]),([8.,0.],[8.,8.]),
    ([-1.,2.],[9.,2.]),([2.,-1.],[2.,9.])])
def test_raster_boundaries_and_corner_contacts(a,b):
    assert set(raster_segments([a],[b],[0,0],1.,8))==oracle(a,b,8)
    assert set(raster_segments([a],[b],[0,0],1.,8,accelerated=False))==oracle(a,b,8)

def one_ray(endpoint,band=(.04,1.035),camera_origin=(0.,0.,.8)):
    origin=np.asarray(camera_origin);endpoint=np.asarray(endpoint)
    ext=np.eye(4);ext[:3,3]=origin;ext[:3,2]=endpoint-origin
    cam=dict(K=np.eye(3),pixel_center_offset=0.,depth_min_m=.1,depth_max_m=3.)
    free,hit,z=project(np.array([[1.]]),cam,ext,band,3.,np.array([-1.,-1.]),.1,40)
    return set(free),set(hit),z

def test_floor_ray_clears_only_in_band_section_no_lift_no_beyond_endpoint():
    free,hit,z=one_ray([2.,0.,0.])
    assert not hit and not len(z)
    # Z reaches .04 at X=1.9: no projected free cells after leaving the band.
    assert 20*40+10 in free
    assert not any(i//40>=29 for i in free)

def test_endpoint_obstacle_and_no_free_behind_wall():
    free,hit,z=one_ray([2.,0.,.18])
    assert hit=={30*40+10} and np.allclose(z,.18)
    assert not any(i//40>30 for i in free)

def test_above_band_ray_stops_at_upper_boundary():
    free,hit,z=one_ray([2.,0.,1.8])
    assert not hit and not any(i//40>=15 for i in free)

def test_parallel_ray_outside_height_band_proves_nothing():
    free,hit,z=one_ray([2.,0.,1.2],camera_origin=(0.,0.,1.2))
    assert not free and not hit

def test_all_pixels_free_ray_contract_and_full_body_navigation():
    c=config();p=DepthV2Policy(c,'board');g=p.grid
    assert g.ray_rule and g.height_count==1 and p.continuous_transit is not None
    g.integrate(frame(floor_and_wall(c)),np.zeros(3));free,hit=g.layers()
    assert free.any() and hit.any()
    assert np.all(abs(g.xy(np.argwhere(hit))[:,0]-2.)<=g.resolution)
    e=p.checker.export()
    assert not bool(e['v2_full_volume_free_proof']) and 'single_height_evidence_fraction' not in e
    assert str(e['v2_free_rule'])==FREE_RULE
    g.free_at[:]=g.time;g.occupied[:]=False;g.revision+=1
    route=RoutePlannerAdapter(c).route(p.checker,[0,0,0],[.6,0,0])
    assert route['complete'] and not route['full_body_3d_checked']

def test_obstacle_wins_over_new_crossing_and_expires_at_original_time():
    c=config();g=FullHeightMap(c)
    g.integrate(frame(floor_and_wall(c)),np.zeros(3))
    old_hit=g.occupied.copy();assert old_hit.any()
    # New ray-free evidence cannot clear any unexpired measured endpoint.
    g.height_free_at[:]=g.time+1
    g.integrate(frame(np.full((48,64),np.nan),2.,1),np.zeros(3))
    assert np.array_equal(g.occupied,old_hit) and not g.free_voxels()[old_hit].any()
    g.integrate(frame(np.full((48,64),np.nan),122.,2),np.zeros(3))
    assert not g.occupied.any()

def test_source_cache_includes_pose_and_depth_and_reset_drops_geometry():
    c=config();g=FullHeightMap(c);d=floor_and_wall(c);f=frame(d)
    a=g._source_projection(f,np.zeros(3),d)
    b=g._source_projection(f,np.zeros(3),d)
    assert g.projection_hits==1 and all(np.array_equal(x,y) for x,y in zip(a,b))
    shifted=g._source_projection(f,np.array([.5,0,0]),d)
    assert not np.array_equal(a[0],shifted[0])
    empty=g._source_projection(f,np.zeros(3),np.full_like(d,np.nan))
    assert not len(empty[0]) and not len(empty[1])
    g.integrate(f,np.zeros(3));g._reset_geometry()
    assert not g.free_voxels().any() and not g.occupied.any()

def test_verified_start_and_brake_checks_remain_active():
    c=config();g=FullHeightMap(c);g.time=1.;x=FullHeightChecker(g,c['development']['stage2_navigation']['depth_v2'])
    x.anchor=np.zeros(3);assert not x.assess([0,0,0])['valid']
    x.v2['verified_start_certificate']=dict(verified=True,fixed_at_original_start=True,support_verified=True,radius_m=.5,z_bounds_m=[.02,1.15]);g.revision+=1
    assert x.assess([0,0,0])['valid'] and not x.assess([1,0,0])['valid']
    ij=g.cells([.27,0]);g.occupied[ij[0],ij[1],0]=True;g.hit_z[tuple(ij)]=.18;g.revision+=1
    assert not x.certify_native_lease([0,0,0],[0,0],[.02,0])

def test_ray_contract_rejects_claim_of_full_volume_proof():
    from rgbd_v2.full_height_map import apply_contract
    c=config();c['development']['stage2_navigation']['depth_v2']['require_full_padded_height']=True
    with pytest.raises(ValueError):apply_contract(c)
