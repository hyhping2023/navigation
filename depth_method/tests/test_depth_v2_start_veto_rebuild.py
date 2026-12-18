"""Fixed-domain veto remains complete across bounded-index overflow and SLAM rebuilds."""
from types import SimpleNamespace
import numpy as np
from rgbd_v2.start_certificate import FixedStartPointVeto,complete_nominal_empty
from test_depth_v2_forward_handoff import verified_config


def fixture():
    config=verified_config();config['development']['stage2_navigation']['depth_v2']['rebuild_start_obstacle_veto']=True
    slam=SimpleNamespace(odoms=[np.zeros(3)],anchor=np.zeros(3))
    slam.source_pose=lambda index,pose:slam.anchor.copy()
    grid=SimpleNamespace(config=config,slam=slam,geometry_epoch=0,sources=[],
                         height_slices=SimpleNamespace(complete=False),current_pose=np.zeros(3))
    veto=FixedStartPointVeto(config);grid.fixed_start_point_veto=veto
    veto.update(grid,[[.4,0,0]],0);veto.finish(grid)
    return grid,veto


def test_all_raw_point_veto_does_not_depend_on_fine_index_capacity():
    grid,veto=fixture()
    assert complete_nominal_empty(grid,np.zeros(3))
    veto.update(grid,[[.4,0,.03]],1);veto.finish(grid)
    assert not complete_nominal_empty(grid,np.zeros(3))


def test_original_start_binding_never_moves_with_the_robot():
    grid,veto=fixture();grid.current_pose=np.array([1.,0,0])
    assert complete_nominal_empty(grid,np.zeros(3))
    assert not complete_nominal_empty(grid,grid.current_pose)


def test_graph_rebuild_requires_the_entire_original_retained_return_prefix():
    grid,veto=fixture();veto.update(grid,[[.6,0,.2]],1);veto.finish(grid)
    grid.sources=[SimpleNamespace(sequence=0),SimpleNamespace(sequence=1)]
    grid.geometry_epoch=1;grid.slam.anchor=np.array([.02,-.01,.01]);veto.begin_rebuild(grid)
    assert not complete_nominal_empty(grid,grid.slam.anchor)
    veto.update(grid,[[.4,0,0]],0);veto.finish(grid)
    assert not complete_nominal_empty(grid,grid.slam.anchor)
    veto.update(grid,[[.6,0,.2]],1);veto.finish(grid)
    assert complete_nominal_empty(grid,grid.slam.anchor)
    assert not complete_nominal_empty(grid,np.zeros(3))


def test_a_corrected_measured_obstacle_vetoes_the_independent_start_certificate():
    grid,veto=fixture();grid.sources=[SimpleNamespace(sequence=0)]
    grid.geometry_epoch=1;veto.begin_rebuild(grid);veto.update(grid,[[.4,0,.025]],0);veto.finish(grid)
    assert not complete_nominal_empty(grid,np.zeros(3))


def test_evicted_original_sources_prevent_reconstructing_a_complete_veto():
    grid,veto=fixture();veto.update(grid,[[.6,0,.2]],1);veto.finish(grid)
    grid.sources=[SimpleNamespace(sequence=1)];grid.geometry_epoch=1
    veto.begin_rebuild(grid);veto.update(grid,[[.6,0,.2]],1);veto.finish(grid)
    assert not complete_nominal_empty(grid,np.zeros(3))


def test_a_truncated_or_resumed_prefix_cannot_claim_original_source_completeness():
    grid,_=fixture();veto=FixedStartPointVeto(grid.config);grid.fixed_start_point_veto=veto
    veto.update(grid,[[.6,0,.2]],5);veto.finish(grid)
    assert not complete_nominal_empty(grid,np.zeros(3))


def test_source_tracking_is_bounded_and_cannot_reenable_after_history_loss():
    grid,veto=fixture();veto.maximum_sources=1
    veto.update(grid,[[.6,0,.2]],1);veto.finish(grid)
    assert veto.lost_history and len(veto.sequences)==1
    grid.geometry_epoch=1;grid.sources=[SimpleNamespace(sequence=0),SimpleNamespace(sequence=1)]
    veto.begin_rebuild(grid);veto.update(grid,[[.4,0,0]],0);veto.update(grid,[[.6,0,.2]],1);veto.finish(grid)
    assert not complete_nominal_empty(grid,np.zeros(3)) and not veto.replayed
