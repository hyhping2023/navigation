"""Exact source reuse must preserve measurement and temporal safety decisions."""
from copy import deepcopy
from pathlib import Path
import numpy as np
from femto_dev.stage2_evidence import SparseRectangleProofCache
from femto_dev.stage2_nav3d import load_nav3d
from test_nav3d_local_history import fixture


def setup():
    c=load_nav3d(Path(__file__).resolve().parents[1]/'config/femto_stage2_nav3d_v5.json')
    camera=deepcopy(c['camera']);camera['K']=[[120.,0.,256.],[0.,120.,256.],[0.,0.,1.]]
    camera['pixel_center_offset']=.5
    depth=np.full((512,512),2.5,np.float32);depth.setflags(write=False)
    settings=c['mapping'];cache=SparseRectangleProofCache(direct_limit=2048,volume_result_limit=100000)
    def query(points,source=depth,transform=None,xy=.025,z=.025,calibration=camera):
        return cache.proof(np.asarray(points),np.eye(4) if transform is None else transform,
            source,calibration,settings,xy,z,1)
    return cache,query,depth,camera


def test_exact_source_results_match_uncached_with_duplicates_permutations_and_new_extents():
    cache,query,_,_=setup();rng=np.random.default_rng(12)
    points=rng.uniform([-.5,-.5,.4],[.5,.5,2.8],size=(150,3))
    expected=query(points)
    assert np.array_equal(query(points[::-1]),expected[::-1])
    assert np.array_equal(query(points[[10,10,2,10]]),expected[[10,10,2,10]])
    assert cache.volume_hits>=154
    bigger=query(points,xy=.25,z=.5)
    cache.volume_result_limit=0
    assert np.array_equal(query(points,xy=.25,z=.5),bigger)


def test_new_invalid_source_and_writable_mutation_never_borrow_a_previous_proof():
    cache,query,depth,_=setup();points=np.array([[0.,0.,1.]])
    assert query(points).all()
    invalid=np.zeros_like(depth);invalid.setflags(write=False)
    assert not query(points,source=invalid).any()
    writable=depth.copy();assert query(points,source=writable).all()
    writable[:]=0
    assert not query(points,source=writable).any()
    assert query(points).all()  # Independent original source remains unchanged.


def test_transform_calibration_and_one_ulp_volume_change_are_distinct_queries():
    cache,query,_,camera=setup();points=np.array([[0.,0.,1.]])
    assert query(points).all();misses=cache.volume_misses
    nearby=points.copy();nearby[0,0]=np.nextafter(0.,1.)
    assert query(nearby).all() and cache.volume_misses==misses+1
    moved=np.eye(4);moved[0,3]=10.
    assert not query(points,transform=moved).any()
    changed=deepcopy(camera);changed['K'][0][2]=1000.
    assert not query(points,calibration=changed).any()


def test_expired_or_over_budget_sources_remain_unknown_after_cache_reuse():
    g,indices,key,depth,camera=fixture()
    g.archive=[(.0,.0,0,camera,depth),(.2,.001,1,camera,depth)]
    assert g.qualify_coarse(indices).all()
    g.free_at.fill(-np.inf);g.seen.fill(0);g.lazy_coarse_certificates.clear();g.revision+=1
    assert g.qualify_coarse(indices).all() and g.rectangle_cache.volume_hits>0
    g.pose_budget=.03
    assert not g.qualify_coarse(indices).any()
    g.pose_budget=.01;g.time=122.
    assert not g.qualify_coarse(indices).any()
    assert g.lazy_coarse_certificates[key][0]<=.2


def test_a_cached_free_volume_cannot_override_a_new_measured_hit():
    g,indices,key,depth,camera=fixture()
    g.archive=[(.0,.0,0,camera,depth),(.2,.001,1,camera,depth)]
    assert g.qualify_coarse(indices).all()
    g.occupied.ravel()[key]=True;g.lazy_last_hit_sequence.ravel()[key]=2;g.revision+=1
    assert not g.qualify_coarse(indices).any() and not g.free_voxels().ravel()[key]
    g.refresh_occupancy(indices)
    assert g.occupied.ravel()[key]  # No four real proofs after this new hit.


def test_geometry_reset_discards_cached_results_and_keeps_original_source_times():
    g,indices,_,depth,camera=fixture()
    g.archive=[(.0,.0,0,camera,depth),(.2,.001,1,camera,depth)]
    assert g.qualify_coarse(indices).all() and g.rectangle_cache.volume_pairs
    g._reset_geometry()
    assert not g.rectangle_cache.volume_pairs and not g.rectangle_cache.volume_results
    assert not g.archive and not np.isfinite(g.free_at).any()
