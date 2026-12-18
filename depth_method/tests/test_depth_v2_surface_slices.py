"""Independent planar fixtures, no invented bridges, exact replay equivalence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbdnav.contracts import pose_matrix, base_from_optical
from rgbd_v2.plane_navigation import TwoPlaneMap, plane_intersections
from rgbd_v2.surface_slices import segment_cells, triangle_cuts, extract, REVISION

PROFILE = Path(__file__).resolve().parents[1]/'config/femto_depth_v2_target_entry_v2.json'


def config(mode=None):
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=4.
    if mode:
        c['development']['stage2_navigation']['depth_v2']['two_plane']['surface_slices']=dict(
            revision=REVISION,mode=mode,batch_rebuild=True,
            free_rule='original_pixel_ray_intersections',height_band_m=0,preserve_original_hits=True)
    return c


@pytest.mark.parametrize('yaw',[0.,.37,-2.2])
def test_optimized_points_equal_independent_world_projection(yaw):
    c=config('equivalent_points');g=TwoPlaneMap(c)
    rng=np.random.default_rng(55)
    d=(1.1+rng.normal(0,.004,(512,512))).astype(np.float32)
    d[50:150,50:150]=0;d[300:400,100:200]=.7
    pose=np.array([.013,-.019,yaw]);f=SimpleNamespace(depth_m=d,time_s=1.,sequence=1)
    g.integrate(f,pose)
    expected=plane_intersections(d,c['camera'],pose_matrix(pose)@base_from_optical(c['camera']),g.z)
    free=np.zeros_like(g.occupied);hit=free.copy()
    for layer,(ff,hh) in enumerate(expected):
        for pts,target in [(ff,free),(hh,hit)]:
            ij=g.cells(pts[:,:2]);ij=ij[g.inside(ij)];target[ij[:,0],ij[:,1],layer]=True
    np.testing.assert_array_equal(g.occupied,hit)
    np.testing.assert_array_equal(g.free_voxels(),free&~hit)


@pytest.mark.parametrize('mode',['equivalent_points','surface_contours'])
def test_rebuild_uses_corrected_sources_and_does_not_leave_old_cells(mode):
    class Graph:
        correction_revision=0;anchor_id=0;offset=np.zeros(3)
        def source_pose(self,anchor,pose):return pose+self.offset
    graph=Graph();g=TwoPlaneMap(config(mode),graph);direct=TwoPlaneMap(config(mode))
    frames=[SimpleNamespace(depth_m=np.full((512,512),1.+i*.004,np.float32),time_s=float(i+1),sequence=i) for i in range(4)]
    for f in frames[:-1]:g.integrate(f,np.zeros(3))
    graph.correction_revision=1;graph.offset=np.array([.17,.11,.2])
    g.integrate(frames[-1],graph.offset)
    for f in frames:direct.integrate(f,graph.offset)
    for field in ['occupied','free_at','hit_at']:
        np.testing.assert_array_equal(getattr(g,field),getattr(direct,field))
    assert len(g.archive)==len(direct.archive)==4
    assert g.rebuilt_this_frame and g.geometry_epoch==1


def test_batch_replay_point_mode_equals_original_expiry_and_revisions():
    class Graph:
        correction_revision=0;anchor_id=0;offset=np.zeros(3)
        def source_pose(self,anchor,pose):return pose+self.offset
    graph=Graph();old=TwoPlaneMap(config(),graph);new=TwoPlaneMap(config('equivalent_points'),graph)
    for i,t in enumerate([0.,.1,.2,119.,121.,121.1]):
        if i in [3,5]:graph.correction_revision+=1;graph.offset+=np.array([.07,-.03,.02])
        f=SimpleNamespace(depth_m=np.full((512,512),1.2,np.float32),time_s=t,sequence=i)
        for g in (old,new):g.integrate(f,graph.offset)
        for field in ['occupied','free_at','hit_at']:
            np.testing.assert_array_equal(getattr(old,field),getattr(new,field))
        assert old.revision==new.revision and old.pose_budget==new.pose_budget
        assert [s[:3] for s in old.archive]==[s[:3] for s in new.archive]


def test_floor_never_becomes_either_plane_obstacle():
    g=TwoPlaneMap(config('surface_contours'))
    d=np.divide(-g.camera_origin[2],g.base_ray[:,:,2],out=np.zeros((512,512)),where=g.base_ray[:,:,2]<0)
    g.integrate(SimpleNamespace(depth_m=d,time_s=0.,sequence=0),np.zeros(3))
    assert g.free_voxels().any() and not g.occupied.any()


def test_surface_mode_retains_original_hits_and_free_ray_evidence():
    old=TwoPlaneMap(config());new=TwoPlaneMap(config('surface_contours'))
    d=np.full((512,512),1.2,np.float32);d[:,250:255]=0;d[:200,:200]=.4
    f=SimpleNamespace(depth_m=d,time_s=0.,sequence=0)
    for g in (old,new):g.integrate(f,np.array([.013,.017,.4]))
    assert np.all(new.occupied[old.occupied])
    np.testing.assert_array_equal(old.free_at,new.free_at)
    # A near/far image discontinuity cannot become a crossing surface.
    for h,segments in zip(new.z,new._surface_last_segments):
        assert np.isfinite(segments).all()


def test_triangle_cut_is_exact_on_known_vertical_wall():
    tri=np.array([[[1.,0.,.12],[1.,.02,.12],[1.,0.,.14]]])
    cuts=triangle_cuts(tri,.13)
    assert cuts.shape==(1,2,2)
    np.testing.assert_allclose(cuts[0,:,0],1.)
    np.testing.assert_allclose(np.sort(cuts[0,:,1]),[0.,.01])
    assert not len(triangle_cuts(tri,.65))


@pytest.mark.parametrize('height',[.12,.14])
def test_vertex_or_coplanar_edge_does_not_lose_endpoint(height):
    tri=np.array([[[1.,0.,.12],[1.,.02,.12],[1.,0.,.14]]])
    cuts=triangle_cuts(tri,height)
    assert len(cuts) and np.isfinite(cuts).all()
    if height==.12:np.testing.assert_allclose(np.sort(cuts[0,:,1]),[0.,.02])


def test_segment_supercover_keeps_corner_crossings_and_grid_boundaries():
    got={tuple(x) for x in segment_cells([[[.005,.005],[.045,.045]]],[0.,0.],.025,10)}
    assert got=={(0,0),(0,1),(1,0),(1,1)}
    got={tuple(x) for x in segment_cells([[[.025,.005],[.025,.045]]],[0.,0.],.025,10)}
    assert got=={(0,0),(0,1),(1,0),(1,1)}


def test_segment_raster_matches_independent_polygon_clipping():
    from femto_dev.stage2_body import clip_rectangle
    rng=np.random.default_rng(80);start=rng.uniform(.01,.09,(60,2))
    end=start+rng.uniform(-.02,.02,(60,2))
    for a,b in zip(start,end):
        actual={tuple(x) for x in segment_cells([[a,b]],[0.,0.],.025,5)}
        expected=set()
        for x in range(5):
            for y in range(5):
                if len(clip_rectangle(np.array([a,b]),np.array([x,y])*.025,(np.array([x,y])+1)*.025)):
                    expected.add((x,y))
        assert actual==expected


def test_contours_cache_eviction_is_bounded_and_recomputes_identically():
    g=TwoPlaneMap(config('surface_contours'));g.plane_cache_limit=1
    d=np.ones((512,512),np.float32)
    first=g._local_intersections(d,1,1.);a=[s.copy() for s in g._surface_last_segments]
    second=g._local_intersections(d,1,1.)
    assert g.plane_cache_bytes<=1 and not g.surface_segment_cache
    for x,y in zip(first,second):
        for xx,yy in zip(x,y):np.testing.assert_array_equal(xx,yy)
    for x,y in zip(a,g._surface_last_segments):np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('condition',['continuous','depth_jump','invalid_diagonal','long_edge','below_plane'])
def test_only_observed_continuous_neighbors_make_cut_segments(condition):
    origin=np.array([0.,0.,1.]);height=.13
    points=np.array([[[.1,0.,.12],[.12,0.,.12]],[[.1,.02,.14],[.12,.02,.14]]])
    d=np.ones((2,2));rays=points-origin
    if condition=='depth_jump':d[1]=2.
    if condition=='invalid_diagonal':d[0,1]=d[1,0]=0.
    if condition=='long_edge':rays[1,:,1]+=.2
    if condition=='below_plane':rays[:,:,2]=-.99
    required=(height-origin[2])/rays[:,:,2]
    values,segments=extract(d,rays,origin,[height],[required],.04,.02,True)
    if condition=='continuous':
        assert len(segments[0])==2
        np.testing.assert_allclose(segments[0][:,:,1],.01)
    else:assert len(segments[0])==0


def test_explicit_candidate_loads_and_default_keeps_original_backend():
    profile=PROFILE.parent/'femto_depth_v2_surface_contours_v1.json'
    c=load_nav3d(profile);g=TwoPlaneMap(c)
    assert g.surface_settings['mode']=='surface_contours'
    assert not TwoPlaneMap(config()).surface_settings
