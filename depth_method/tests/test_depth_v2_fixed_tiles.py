"""Fixed proof tiles cover actual prisms and preserve all source/obstacle gates."""
import numpy as np
import pytest
from rgbd_v2.tile_cover import tiled_prisms,prove_tile_intersection,box_vertices
from rgbd_v2.proof_cache import VolumeProofCache
from rgbd_v2.volume_cover import box_polygon
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.occupied_refinement import raster_envelopes
from test_depth_v2_forward_handoff import verified_config
from test_depth_v2_traversability import source
from test_depth_v2_volume_cover import inside


@pytest.mark.parametrize('pose',[[.7,.1,0.],[.8,-.3,.6],[-.4,.5,-.8]])
def test_closed_tiles_cover_all_of_the_original_rotated_prism(pose):
    polygon=box_polygon([0,0,.13],[.62,.54,.22],pose)
    vertices=np.array([[*p,z] for p in polygon for z in [.02,.24]])
    points=np.random.default_rng(5).uniform([-1,-1,.015],[1.3,1.3,.25],(15000,3))
    required=inside(points[:,:2],polygon)&(points[:,2]>=.02)&(points[:,2]<=.24)
    covered=np.zeros(len(points),bool)
    for key,part,tile in tiled_prisms(vertices):
        assert (tile.min(0)<=part.min(0)+1e-12).all() and (tile.max(0)>=part.max(0)-1e-12).all()
        covered|=inside(points[:,:2],part[::2,:2])&(points[:,2]>=part[:,2].min())&(points[:,2]<=part[:,2].max())
    assert required.sum()>100 and np.array_equal(covered,required)


def fixture():
    c=verified_config();c['mapping']['extent_m']=4.
    settings=c['development']['stage2_navigation']['depth_v2']
    settings.update(direct_cover_budget_s=5.,fixed_spatial_tile_cover=dict(enabled=True,xy_pitch_m=.05,z_step_m=.2,writes_free_map=False))
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    depth=source(g,1);depth.setflags(write=True);depth[:]=2.8;depth.setflags(write=False)
    checker=DepthV2Checker(g,settings);checker.anchor=np.zeros(3)
    return g,checker


def test_neighboring_queries_reuse_original_spatial_witnesses_without_writing_free_map():
    g,x=fixture()
    assert x.assess_execution([.8,0,0])['valid']
    second=x.assess_execution([.805,0,0]);assert second['valid']
    proofs=[tile['proof'] for part in second['required_volume_audit'] for tile in part['free_proof']['tiles']]
    assert any(proof.get('reused_qualified_witnesses') for proof in proofs)
    assert not np.isfinite(g.free_at).any()
    assert not x.assess_execution([.805,0,0],evaluation_time_s=200.)['valid']
    g.archive.clear();assert not x.assess_execution([.805,0,0])['valid']


def test_new_point_vetoes_a_previously_free_tile_and_complete_braking_batch():
    g,x=fixture();assert x.certify_native_lease([.8,0,0],[0,0],[.06,0])
    p=np.array([[.8,0,.1]]);e=np.full((1,3),.001);g.height_slices.add(p,e,2,0.)
    ids,low,high=raster_envelopes(p-e,p+e,g.resolution,np.r_[g.origin,g.p['z_min_m']],np.array(g.occupied.shape))
    g.occupied.ravel()[ids]=True;g.occupied_envelopes.add(ids,low,high,2);g.revision+=1
    assert not x.assess_execution([.8,0,0])['valid']
    assert not x.certify_native_lease([.8,0,0],[0,0],[.06,0])


def test_fixed_subnodes_join_actual_views_and_keep_original_source_qualification():
    from time import perf_counter
    g,x=fixture();g.archive=[]
    g.config['development']['stage2_navigation']['depth_v2']['source_volume_proof_mode']='pixel_cell_clipped_convex_volume'
    matrix=np.eye(4);matrix[2,3]=1.;center=int(g.camera['K'][0][2])
    for sequence in range(2):
        depth=np.full((512,512),2.8,np.float32)
        if sequence==0:depth[:,center+3:]=np.nan
        else:depth[:,:center-3]=np.nan
        depth.setflags(write=False);g.archive.append((0.,0.,sequence,matrix,depth))
    tile=box_vertices(np.array([-.05,-.05,.1]),np.array([.05,.05,.2]));proofs=VolumeProofCache()
    assert not proofs.certify(g,tile,0.,0.)['valid']
    result=prove_tile_intersection(proofs,g,tile,tile,0.,0.,perf_counter()+5.,{})
    assert result['valid'] and result['qualification']=='complete_shared_spatial_partition'
    assert not prove_tile_intersection(proofs,g,tile,tile,200.,0.,perf_counter()+5.,{})['valid']


def test_unneeded_unknown_corners_do_not_block_the_required_convex_intersection():
    from time import perf_counter
    g,x=fixture();g.config['development']['stage2_navigation']['depth_v2']['source_volume_proof_mode']='pixel_cell_clipped_convex_volume'
    timestamp,budget,seq,matrix,depth=g.archive[0];changed=depth.copy();center=int(g.camera['K'][0][2])
    changed[center+2:,center+2:]=np.nan;changed.setflags(write=False)
    g.archive[0]=(timestamp,budget,seq,matrix,changed)
    tile=box_vertices(np.array([-.1,-.1,.1]),np.array([.1,.1,.2]))
    triangle=np.array([[x,y,z] for x,y in [(-.09,-.09),(.09,-.09),(-.09,.09)] for z in [.1,.2]])
    proofs=VolumeProofCache();assert not proofs.certify(g,tile,0.,0.)['valid']
    result=prove_tile_intersection(proofs,g,triangle,tile,0.,0.,perf_counter()+5.,{})
    assert result['valid'] and not result['covers_full_node']
