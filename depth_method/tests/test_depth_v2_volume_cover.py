"""Coverage, stale-source rejection and new-obstacle veto for direct proofs."""
from pathlib import Path
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from rgbd_v2.evidence_map import DepthV2EvidenceMap
from rgbd_v2.legacy_adapter import DepthV2Checker
from rgbd_v2.volume_cover import subtract_convex,unknown_prisms,box_polygon
from rgbd_v2.proof_cache import VolumeProofCache
from test_depth_v2_forward_handoff import verified_config,prism
from test_depth_v2_traversability import source


def inside(points,polygon):
    polygon=np.asarray(polygon);edge=np.roll(polygon,-1,axis=0)-polygon
    relative=np.asarray(points)[:,None,:]-polygon[None,:,:]
    cross=edge[None,:,0]*relative[:,:,1]-edge[None,:,1]*relative[:,:,0]
    return (cross>=-1e-12).all(1)


def test_convex_subtraction_covers_exactly_the_outside():
    square=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    triangle=np.array([[-.8,-.6],[.7,-.6],[.1,.9]])
    pieces=subtract_convex(square,triangle)
    points=np.random.default_rng(4).uniform(-.99,.99,(3000,2))
    result=np.array([inside(points,p) for p in pieces]).sum(0)
    assert np.array_equal(result>0,~inside(points,triangle))
    assert (result<=1).all()


@pytest.mark.parametrize('pose',[[.2,0,0],[.3,.1,.4],[.8,.2,.7]])
def test_all_uncovered_required_body_points_belong_to_measured_cover(pose):
    c=verified_config();c['mapping']['extent_m']=4.;g=DepthV2EvidenceMap(c);g.current_pose=np.zeros(3);g.time=0.
    x=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2']);x.anchor=np.zeros(3)
    points=np.random.default_rng(5).uniform([-1,-1,.021],[1,1,1.034],(50000,3))
    required=np.zeros(len(points),bool);known=np.linalg.norm(points[:,:2],axis=1)<=.5
    for box in x.body.boxes:
        lo,hi=x.body.z_bounds(box);required|=inside(points[:,:2],box_polygon(box.center,box.size,pose,x.body.margin))&(points[:,2]>=lo)&(points[:,2]<=hi)
    for box in c['robot']['collision_boxes_base']:
        lo=box['center'][2]-box['size'][2]/2;hi=box['center'][2]+box['size'][2]/2
        known|=inside(points[:,:2],box_polygon(box['center'],box['size'],g.current_pose))&(points[:,2]>=lo)&(points[:,2]<=hi)
    covered=np.zeros(len(points),bool)
    for _,vertices in unknown_prisms(x,pose):
        covered|=inside(points[:,:2],vertices[::2,:2])&(points[:,2]>=vertices[:,2].min())&(points[:,2]<=vertices[:,2].max())
    assert (required&~known).sum()>20
    assert covered[required&~known].all()
    assert not (covered&~required).any()


def fixture():
    c=verified_config();c['mapping']['extent_m']=4.
    s=c['development']['stage2_navigation']['depth_v2'];s['cover_cache_quantum_m']=.002;s['reuse_qualified_volume_witnesses']=True
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    source(g,0,0.)
    return g,VolumeProofCache(500,8*1024*1024)


def test_outward_cover_and_cached_original_witness_stay_bounded_and_expire():
    g,cache=fixture();vertices=prism(-.1,.1,-.1,.1,.1,.2)
    first=cache.certify(g,vertices,0.,0.);assert first['valid']
    cover=np.asarray(first['proof_vertices_m'])
    assert (cover.min(0)<=vertices.min(0)).all() and (cover.max(0)>=vertices.max(0)).all()
    reused=cache.certify(g,vertices,1.,0.);assert reused['valid'] and reused['reused_qualified_witnesses']
    assert reused['witnesses'][0]['time_s']==0.
    assert not cache.certify(g,vertices,200.,0.)['valid']
    assert cache.payload_bytes+cache.source_bytes+cache.positive_bytes<=cache.maximum_bytes


def test_pose_budget_and_source_mutation_cannot_reuse_a_free_certificate():
    g,cache=fixture();vertices=prism(-.1,.1,-.1,.1,.1,.2)
    assert cache.certify(g,vertices,0.,0.)['valid']
    assert not cache.certify(g,vertices,0.,.1)['valid']
    timestamp,budget,sequence,matrix,depth=g.archive[0]
    changed=np.full_like(depth,np.nan);changed.setflags(write=False)
    g.archive[0]=(timestamp,budget,sequence,matrix,changed)
    assert not cache.certify(g,vertices,0.,0.)['valid']


def test_direct_cover_checks_whole_body_and_new_measured_obstacle_vetoes():
    from rgbd_v2.occupied_refinement import raster_envelopes
    c=verified_config();c['mapping']['extent_m']=4.
    s=c['development']['stage2_navigation']['depth_v2'];s['direct_cover_budget_s']=5.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    depth=source(g,0,0.);g.archive[0][4].setflags(write=True);g.archive[0][4][:]=2.8;g.archive[0][4].setflags(write=False)
    x=DepthV2Checker(g,s);x.anchor=np.zeros(3)
    assert x.assess_execution([.8,0,0])['valid']
    p=np.array([[.8,0,.1]]);e=np.full((1,3),.001)
    g.height_slices.add(p,e,1,0.)
    ids,lo,hi=raster_envelopes(p-e,p+e,g.resolution,np.r_[g.origin,g.p['z_min_m']],np.array(g.occupied.shape))
    g.occupied.ravel()[ids]=True;g.occupied_envelopes.add(ids,lo,hi,1);g.revision+=1
    assert not x.assess_execution([.8,0,0])['valid']


def test_direct_cover_without_original_depth_does_not_authorize_departure():
    c=verified_config();c['mapping']['extent_m']=4.
    g=DepthV2EvidenceMap(c);g.time=0.;g.current_pose=np.zeros(3)
    x=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2']);x.anchor=np.zeros(3)
    report=x.assess_execution([.8,0,0])
    assert not report['valid'] and report['assessment_complete'] is False


def test_outward_height_endpoints_are_covered_without_ulp_sized_slabs():
    c=verified_config();g=DepthV2EvidenceMap(c);g.current_pose=np.zeros(3)
    x=DepthV2Checker(g,c['development']['stage2_navigation']['depth_v2']);x.anchor=np.zeros(3)
    parts=list(unknown_prisms(x,[.8,0,0]))
    assert parts and all(np.ptp(v[:,2])>.1 for _,v in parts)
    for box in x.body.boxes:
        vertices=np.concatenate([v for name,v in parts if name==box.name])
        assert vertices[:,2].min()==x.body.z_bounds(box)[0]
        assert vertices[:,2].max()==x.body.z_bounds(box)[1]


def test_disjoint_measured_views_jointly_prove_complete_volume_but_not_unknown_gap():
    from time import perf_counter
    from rgbd_v2.volume_cover import prove_partition
    g,cache=fixture();g.archive=[]
    s=g.config['development']['stage2_navigation']['depth_v2']
    s['source_volume_proof_mode']='pixel_cell_clipped_convex_volume'
    matrix=np.eye(4);matrix[2,3]=1.
    midpoint=int(g.camera['K'][0][2]);vertices=prism(-.4,.4,-.05,.05,.1,.2)
    for sequence in range(2):
        depth=np.full((512,512),2.,np.float32)
        if sequence==0:depth[:,midpoint+3:]=np.nan
        else:depth[:,:midpoint-3]=np.nan
        depth.setflags(write=False);g.archive.append((0.,0.,sequence,matrix,depth))
    assert not cache.certify(g,vertices,0.,0.)['valid']
    result=prove_partition(cache,g,vertices,0.,0.,perf_counter()+5.)
    assert result['valid'] and result['qualification']=='complete_source_backed_partition'
    assert not prove_partition(cache,g,vertices,200.,0.,perf_counter()+5.)['valid']
    for i,row in enumerate(g.archive):
        depth=row[4].copy();depth[:,midpoint-2:midpoint+3]=np.nan;depth.setflags(write=False)
        g.archive[i]=(*row[:4],depth)
    assert not prove_partition(cache,g,vertices,0.,0.,perf_counter()+5.)['valid']


def test_weak_source_cache_retains_results_without_retaining_archived_images():
    import gc
    import weakref
    g,cache=fixture();g.config['development']['stage2_navigation']['depth_v2']['weak_source_proof_cache']=True
    vertices=prism(-.1,.1,-.1,.1,.1,.2)
    assert cache.certify(g,vertices,0.,0.)['valid']
    ref=weakref.ref(g.archive[0][4]);g.archive.clear();gc.collect()
    assert ref() is None and cache.source_bytes==0
    assert not cache.certify(g,vertices,0.,0.)['valid']


def test_fixed_start_stream_survives_storage_overflow_but_never_an_unchecked_return():
    from rgbd_v2.start_certificate import complete_nominal_empty,update_start_obstacle_veto
    c=verified_config();c['development']['stage2_navigation']['depth_v2']['incremental_start_obstacle_veto']=True
    g=DepthV2EvidenceMap(c);g.complete_envelope_slice_revision=g.height_slices.revision
    assert complete_nominal_empty(g,np.zeros(3))
    g.height_slices.maximum_bytes=1
    for point in [[.7,0,.1],[.2,0,.1]]:
        points=np.array([point]);g.height_slices.add(points,.001,1,0.)
        update_start_obstacle_veto(g,points);g.complete_envelope_slice_revision=g.height_slices.revision
        assert complete_nominal_empty(g,np.zeros(3)) is (point[0]>.5)
    assert not complete_nominal_empty(g,np.array([1.,0,0]))
    g.height_slices.add(np.array([[.1,0,.1]]),.001,2,0.);g.complete_envelope_slice_revision=g.height_slices.revision
    assert not complete_nominal_empty(g,np.zeros(3))
    h=DepthV2EvidenceMap(c);h.complete_envelope_slice_revision=h.height_slices.revision
    assert complete_nominal_empty(h,np.zeros(3))
    h.height_slices.maximum_bytes=1;h.height_slices.add(np.array([[.1,0,.1]]),.001,2,0.)
    h.complete_envelope_slice_revision=h.height_slices.revision
    assert not complete_nominal_empty(h,np.zeros(3))
