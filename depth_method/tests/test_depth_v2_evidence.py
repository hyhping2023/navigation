"""Compression and source rules are independent of the planner implementation."""
import numpy as np
import pytest
from rgbd_v2.voxel_index import OccupiedVoxelIndex
from rgbd_v2.evidence_store import EvidenceStore
from rgbd_v2.contracts import Witness


def test_sparse_voxels_cover_every_original_return_including_one_thin_leg():
    rng=np.random.default_rng(56)
    wall=rng.uniform([1.,-.5,0],[1.,.5,1.],size=(1000,3))
    points=np.concatenate((wall,[[.2,.1,.7]]))
    index=OccupiedVoxelIndex(.05);keys=index.add_returns(0,points,.002)
    keyset=set(map(tuple,keys))
    assert all(tuple(k) in keyset for k in np.floor(points/.05).astype(int))
    assert tuple(np.floor(np.array([.2,.1,.7])/.05).astype(int)) in keyset
    assert len(keys)<len(points)


def test_original_near_edge_is_not_replaced_by_the_average_point():
    points=np.array([[.001,.001,.001]]+[[.049,.049,.049]]*50)
    index=OccupiedVoxelIndex(.05);index.add_returns(0,points)
    low,high=index.bounds()
    assert np.any((low<=points[0]).all(1)&(high>=points[0]).all(1))
    assert points.mean(0)[0]>.04


def test_uncertainty_crossing_voxel_boundaries_keeps_all_intersected_cells():
    index=OccupiedVoxelIndex(.05)
    keys=index.add_returns(0,[[.049,.049,.049]],.004)
    assert set(map(tuple,keys))=={(i,j,k) for i in (0,1) for j in (0,1) for k in (0,1)}


def test_closed_boundary_return_keeps_adjacent_cells():
    index=OccupiedVoxelIndex(.05);keys=index.add_returns(0,[[.05,.05,.05]])
    assert len(keys)==8


def test_original_source_cannot_be_mutated_or_replaced():
    index=OccupiedVoxelIndex();points=np.array([[.12,.13,.14]])
    index.add_returns(4,points);points[:]=10
    assert (2,2,2) in index.hits
    with pytest.raises(ValueError):index.add_returns(4,points)
    with pytest.raises(ValueError):index.sources[4][:]=0


@pytest.mark.parametrize('states,expected',[([0,1,1],0),([2,0,1],2),([1,1],1),([],0)])
def test_coarse_aggregation_preserves_unknown_and_any_occupied(states,expected):
    assert OccupiedVoxelIndex.aggregate(states)==expected


def test_recent_proof_then_two_static_sources_then_expiry():
    store=EvidenceStore();key='exact-volume'
    store.observe(key,Witness(1,1.,0.),complete_free=True)
    assert store.qualify(key,2.,0.)[0]
    assert not store.qualify(key,5.,0.)[0]
    store.observe(key,Witness(2,2.,0.),complete_free=True)
    assert store.qualify(key,5.,0.)[0]
    assert not store.qualify(key,123.,0.)[0]


def test_duplicate_source_cannot_become_two_independent_observations():
    store=EvidenceStore();store.observe('v',Witness(1,1.,0.),complete_free=True)
    with pytest.raises(ValueError):store.observe('v',Witness(1,1.1,0.),complete_free=True)


def test_occupied_volume_does_not_clear_by_ttl_or_single_free_return():
    store=EvidenceStore();store.observe('v',Witness(0,0,0),occupied=True)
    assert store.occupied('v',10000)
    store.observe('v',Witness(1,.2,0),complete_free=True)
    assert store.occupied('v',1.) and not store.qualify('v',1.,0)[0]


def test_four_distinct_spaced_complete_proofs_clear_an_obstacle():
    store=EvidenceStore();store.observe('v',Witness(0,0,0),occupied=True)
    for i in range(1,5):store.observe('v',Witness(i,i*.2,0),complete_free=True)
    assert not store.occupied('v',1.) and store.qualify('v',1.,0)[0]


def test_four_fast_frames_do_not_count_as_four_spaced_clearances():
    store=EvidenceStore();store.observe('v',Witness(0,0,0),occupied=True)
    for i in range(1,5):store.observe('v',Witness(i,i*.01,0),complete_free=True)
    assert store.occupied('v',1.)


def test_new_hit_cancels_previous_free_clearance_progress():
    store=EvidenceStore();store.observe('v',Witness(0,0,0),occupied=True)
    for i in range(1,4):store.observe('v',Witness(i,i*.2,0),complete_free=True)
    store.observe('v',Witness(4,.8,0),occupied=True)
    store.observe('v',Witness(5,1.,0),complete_free=True)
    assert store.occupied('v',1.)


def test_static_pose_budget_is_checked_without_claiming_actual_error_bound():
    store=EvidenceStore()
    for i in (1,2):store.observe('v',Witness(i,float(i),0),complete_free=True)
    assert store.qualify('v',10,.025)[0]
    assert not store.qualify('v',10,.026)[0]
    assert not store.qualify('v',10,-.001)[0]


def test_geometry_reset_does_not_refresh_old_evidence():
    store=EvidenceStore();store.observe('v',Witness(1,1,0),complete_free=True)
    store.reset_geometry()
    assert not store.qualify('v',2,0)[0]


def test_source_metadata_eviction_does_not_clear_occupied_geometry():
    index=OccupiedVoxelIndex(maximum_sources=2)
    for i in range(3):index.add_returns(i,[[i+.12,.13,.14]])
    assert len(index.sources)==2 and 0 not in index.sources
    assert (2,2,2) in index.hits


def test_native_collision_projection_keeps_all_adapter_valid_points():
    from femto_dev.stage2_nav3d import load_nav3d
    from femto_dev.navigation import NativeAdapter,NativeFrame
    from rgbd_v2.projection import measured_returns
    from rgbdnav.contracts import base_from_optical,pose_matrix,transform
    c=load_nav3d();adapter=NativeAdapter(c)
    rng=np.random.default_rng(5);depth=rng.uniform(.25,2.88,(512,512)).astype(np.float32)
    depth[10:30,:]=np.nan;depth[30:40,:]=0
    frame=NativeFrame(np.zeros((720,1280,3),np.uint8),depth,0,0,0,0)
    _,points,*_=adapter.project(frame);pose=[.1,-.2,.3]
    world,error,metadata=measured_returns(frame,adapter,pose,c)
    expected=transform(points,pose_matrix(pose)@base_from_optical(c['camera']))
    assert np.array_equal(world,expected)
    assert metadata['valid_returns']==len(points) and metadata['pixel_stride']==1
    assert error.shape==world.shape and (error>=0).all()
