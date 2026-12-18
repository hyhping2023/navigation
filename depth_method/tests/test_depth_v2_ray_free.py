"""Ray-free coverage must resolve coarse floor cells without inventing freedom."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.layered_map import LayeredMap
from rgbd_v2.diagnostics import export_layers
from rgbd_v2.ray_free import RayFreeSpace
from rgbd_v2.tile_cover import box_vertices
from rgbd_v2.pixel_volume import convex_volume_pixel_proof
from rgbdnav.contracts import base_from_optical
from test_depth_v2_height_slices import floor


ROOT=Path(__file__).resolve().parents[1]
PROFILE=ROOT/'config/femto_depth_v2_ray_free_original_v1.json'


def fixture():
    c=load_nav3d(PROFILE);c['mapping']['extent_m']=2.
    settings=c['development']['stage2_navigation']['depth_v2']
    settings['ray_free_space']['columns_per_layer_per_frame']=2048
    settings['ray_free_space']['exact_pixel_fallback_volumes_per_frame']=0
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    return g,DepthV2Checker(g,settings)


def observe(g,sequence=0,stamp=0.,depth=None,matrix=None):
    if depth is None:depth=np.full((512,512),2.8,np.float32)
    depth=depth.copy();depth.setflags(write=False)
    if matrix is None:matrix=np.eye(4);matrix[2,3]=1.
    g.time=stamp
    entry=(stamp,g.pose_budget,sequence,matrix,depth)
    g.archive.append(entry);g.ray_free.integrate(g,entry);g.evidence_revision+=1
    return entry


def projection(g,index=0):
    return g.ray_free.project(g,g.ray_free.body)[index]['free_until']>=g.time


def test_original_and_ideal_profiles_are_explicit_and_do_not_change_original_sensor_errors():
    original=load_nav3d(PROFILE)
    old=load_nav3d(ROOT/'config/femto_depth_v2_verified_start_original_sync_v3.json')
    ideal=load_nav3d(ROOT/'config/femto_depth_v2_ray_free_ideal_v1.json')
    assert original['robot']==old['robot'] and original['mapping']==old['mapping']
    assert original['mapping']['depth_error_constant_m']==.015
    assert ideal['mapping']['depth_error_constant_m']==.001
    assert 'ray_free_space' not in old['development']['stage2_navigation']['depth_v2']


def test_full_measured_ray_coverage_makes_layers_green_without_a_coarse_free_voxel():
    g,x=fixture();observe(g);x.sync()
    exported=export_layers(x.layers)
    assert not g.free_voxels().any()
    assert exported['body_0_free'].any() and exported['body_1_free'].any()
    assert str(exported['v2_free_projection_mode'])=='source_backed_exact_height_intersections'
    baseline=LayeredMap(x.body,eager_heading_masks=False)
    baseline.update(replace(x.layers.snapshot,height_free=None))
    assert not baseline.layers[0][3].any()


def test_surface_before_farther_slabs_never_clears_space_behind_it():
    g,_=fixture();observe(g,depth=np.full((512,512),1.14,np.float32))
    cell=tuple(g.cells([.025,.025]));band=g.ray_free.bands[0]
    assert (band['witnesses'][*cell,0]>=0).any()
    assert not (band['witnesses'][*cell,-1]>=0).any()
    assert not projection(g)[cell]


@pytest.mark.parametrize('invalid',[0.,float('nan'),float('inf')])
def test_invalid_returns_supply_no_free_space(invalid):
    g,_=fixture();observe(g,depth=np.full((512,512),invalid,np.float32))
    assert not projection(g).any()


def test_one_invalid_intersected_pixel_prevents_whole_column_freedom():
    g,_=fixture();depth=np.full((512,512),2.8,np.float32);depth[256,256]=np.nan
    observe(g,depth=depth)
    assert not projection(g)[tuple(g.cells([.025,.025]))]
    assert projection(g).any()


def test_one_recent_source_expires_but_two_real_sources_support_static_memory():
    g,_=fixture();observe(g);g.time=3.5
    assert not projection(g).any()
    observe(g,1,3.5);g.time=7.
    assert projection(g).any()
    g.time=121.
    assert not projection(g).any()


@pytest.mark.parametrize('change',['depth','matrix','eviction','budget','error_contract'])
def test_free_cache_rechecks_source_identity_pose_presence_and_budget(change):
    g,_=fixture();entry=observe(g);assert projection(g).any()
    if change=='depth':
        depth=np.full_like(entry[4],np.nan);depth.setflags(write=False)
        g.archive[0]=(*entry[:4],depth)
    elif change=='matrix':
        matrix=entry[3].copy();matrix[0,3]+=.1
        g.archive[0]=(*entry[:3],matrix,entry[4])
    elif change=='eviction':g.archive.clear()
    elif change=='error_contract':g.p['depth_error_constant_m']=.5
    else:g.pose_budget+=.026
    assert not projection(g).any()


def test_duplicate_sequence_never_counts_as_two_static_observations():
    g,_=fixture();entry=observe(g);g.ray_free.integrate(g,entry);g.time=4.
    assert not projection(g).any()


@pytest.mark.parametrize('evicted',[False,True])
def test_reintegrating_a_reused_sequence_with_invalid_depth_cannot_rebind_old_proofs(evicted):
    g,_=fixture();entry=observe(g);assert projection(g).any()
    if evicted:g.ray_free.sources.clear()
    g.archive.clear()
    observe(g,sequence=0,stamp=.1,depth=np.full_like(entry[4],np.nan))
    assert not projection(g).any()


def test_a_real_thin_obstacle_vetoes_the_same_cached_free_column():
    g,x=fixture();observe(g);x.sync();assert x.layers.check_body([0,0,0]).valid
    point=np.array([[.025,.025,.03]])
    from rgbd_v2.occupied_refinement import raster_envelopes
    ids,low,high=raster_envelopes(point,point,g.resolution,np.r_[g.origin,g.p['z_min_m']],np.asarray(g.occupied.shape))
    g.occupied.ravel()[ids]=True;g.occupied_envelopes.add(ids,low,high,1)
    g.height_slices.add(point,0.,1,.1);g.revision+=1;g.evidence_revision+=1;x.sync()
    assert not x.layers.check_body([0,0,0]).valid
    assert export_layers(x.layers)['body_0_occupied'][tuple(g.cells(point[0,:2]))]


def test_writable_depth_does_not_create_persistent_free_proofs():
    g,_=fixture();entry=(0.,0.,0,np.eye(4),np.ones((512,512),np.float32))
    g.archive.append(entry);g.ray_free.integrate(g,entry)
    assert not projection(g).any()


def test_new_measured_obstacle_and_original_floor_uncertainty_veto_cached_free():
    g,x=fixture();observe(g);x.sync();assert x.layers.check_body([0,0,0]).valid
    floor(g,.03);g.evidence_revision+=1;x.sync()
    assert not x.layers.check_body([0,0,0]).valid
    assert x.layers.layers[0][4].any()


def test_complete_layers_bypass_expensive_direct_body_cover(monkeypatch):
    g,x=fixture();observe(g)
    def forbidden(*args,**kwargs):raise AssertionError('Repeated expensive direct cover')
    monkeypatch.setattr(x.direct_cover,'assess',forbidden)
    report=x.assess_execution([0,0,0])
    assert report['valid'] and report['reason']=='v2_ray_free_layered_body_certified'
    assert report['assessment_complete'] and not report['prior_written_to_map']


def test_fast_negative_probe_never_builds_a_missing_volume_diagnostic(monkeypatch):
    g,x=fixture();x.sync()
    def forbidden(*args,**kwargs):raise AssertionError('Unneeded missing-volume allocation')
    monkeypatch.setattr(x.layers,'_query',forbidden)
    assert x.layers.try_certify_body([0,0,0]) is None


def test_known_occupied_rejection_precedes_any_ray_layer_build(monkeypatch):
    g,x=fixture();floor(g,.03)
    def forbidden(*args,**kwargs):raise AssertionError('Expensive layers built on a known rejection')
    monkeypatch.setattr(g.ray_free,'project',forbidden)
    report=x.assess_execution([0,0,0])
    assert not report['valid'] and report['v2_state']=='UNCERTAINTY_OVERLAP'


def test_only_the_actual_twenty_mm_height_intersection_is_published():
    g,x=fixture()
    camera=g.camera;matrix=base_from_optical(camera)
    u,v=np.meshgrid(np.arange(512)+.5,np.arange(512)+.5)
    k=np.asarray(camera['K']);rays=np.stack(((u-k[0,2])/k[0,0],(v-k[1,2])/k[1,1],np.ones_like(u)),axis=-1)
    direction=rays@matrix[:3,:3].T
    with np.errstate(divide='ignore',invalid='ignore'):depth=(-matrix[2,3]/direction[:,:,2]).astype(np.float32)
    depth[(depth<camera['depth_min_m'])|(depth>camera['depth_max_m'])]=np.nan;depth.setflags(write=False)
    entry=(0.,0.,0,np.linalg.inv(matrix),depth);g.archive=[entry]
    cell=g.cells([.525,.025]);low=np.r_[g.origin+cell*g.resolution,x.body.z_bounds(x.body.boxes[0])[0]]
    high=np.r_[low[:2]+g.resolution,x.body.z_bounds(x.body.boxes[0])[1]]
    vertices=box_vertices(low,high)
    ideal=dict(g.p,depth_error_constant_m=.001,depth_error_quadratic_m=.0001)
    assert convex_volume_pixel_proof(vertices,entry[3],depth,camera,ideal)
    # The published proof belongs to an explicit ideal-only fixture.
    g.p.update(ideal)
    proof=dict(valid=True,witnesses=[dict(sequence=0,time_s=0.,pose_budget_m=0.)])
    g.ray_free.publish(g,vertices,proof)
    assert projection(g)[tuple(cell)]
    assert not g.free_voxels().any()
    assert g.ray_free.bands[0]['bounds'][0][0]==pytest.approx(.02)
    assert not projection(g,1)[tuple(cell)]


def test_partial_xy_volume_is_never_promoted_to_an_entire_cell():
    g,_=fixture();observe(g)
    g.ray_free=RayFreeSpace(g,g.ray_free_settings)
    proof=dict(valid=True,witnesses=[dict(sequence=0,time_s=0.,pose_budget_m=0.)])
    g.ray_free.publish(g,box_vertices([.001,.001,.02],[.049,.049,.24]),proof)
    assert not projection(g).any()


def test_pending_means_bounded_uncomputed_work_not_missing_depth():
    g,x=fixture();g.ray_free.settings['columns_per_layer_per_frame']=1;observe(g);x.sync()
    assert export_layers(x.layers)['body_0_uncomputed'].any()
    g.ray_free.settings['columns_per_layer_per_frame']=2048;observe(g,1,.1,depth=np.full((512,512),np.nan,np.float32));x.sync()
    assert not export_layers(x.layers)['body_0_uncomputed'].any()


def test_geometry_rebuild_invalidates_all_free_witnesses():
    g,_=fixture();observe(g);assert projection(g).any()
    g._reset_geometry();g.time=1.
    assert not projection(g).any() and not g.ray_free.sources


def test_free_index_capacity_is_explicit_and_cannot_silently_drop_obstacles():
    g,_=fixture();settings=dict(g.ray_free_settings,maximum_bytes=1)
    with pytest.raises(ValueError,match='capacity'):RayFreeSpace(g,settings)


def test_new_height_coverage_invalidates_heading_masks_and_source_expiry_removes_green():
    g,x=fixture();observe(g);x.sync();assert x.layers.check_body([0,0,0]).valid
    count=x.layers.mask_builds;g.time=4.;x.sync()
    assert not x.layers.check_body([0,0,0]).valid
    assert x.layers.mask_builds==count and x.layers.mask_region_updates>0
