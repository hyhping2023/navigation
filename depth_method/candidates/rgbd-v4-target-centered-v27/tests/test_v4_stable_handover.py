"""Stopped semantic consensus and corrected evidence must not erase history."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.task_region import RegionTrack
from rgbd_v4.operable import OperablePolicy
import rgbd_v4.operable as module
from test_v4_target_centered import setup_track

@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    return load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v10.json')

@pytest.fixture
def policy(config):
    p=OperablePolicy(config,'board');yield p;p.shutdown()

def track(config):
    t,f,m=setup_track(config,np.tile([1.,0.,.8],(100,1)))
    r=RegionTrack(config,'board',t.adapter,t.odometry)
    assert r.update_native(f,np.zeros(3),[dict(mask=m,score=.99)])
    return r,f,m

def test_same_instance_view_change_needs_independent_stopped_consensus(config):
    r,f,m=track(config);region=r.center().copy();r.view_refresh_allowed_since_s=2.
    f.sequence=2;f.time_s=2.
    assert not r.update_native(f,np.array([.28,0.,0.]),[dict(mask=m,score=.99)])
    assert r.fix['time_s']==1.
    f.sequence=3;f.time_s=2.1
    assert not r.update_native(f,np.array([.28,0.,0.]),[dict(mask=m,score=.99)])
    f.sequence=4;f.time_s=2.3
    assert r.update_native(f,np.array([.28,0.,0.]),[dict(mask=m,score=.99)])
    assert np.allclose(r.center(),region) and r.region['time_s']==1.
    assert r.fix['time_s']==2.3 and r.latest_center()[0]>region[0]+.25

def test_unstopped_or_different_instance_cannot_refresh_center(config):
    r,f,m=track(config)
    for i in range(4):
        f.sequence+=1;f.time_s+=.3
        assert not r.update_native(f,np.array([.28,0,0]),[dict(mask=m,score=.99)])
    r.view_refresh_allowed_since_s=2.
    for i in range(4):
        f.sequence+=1;f.time_s+=.3
        assert not r.update_native(f,np.array([.5,0,0]),[dict(mask=m,score=.99)])
    assert r.fix['time_s']==1.

def test_motion_between_views_resets_consensus(config):
    r,f,m=track(config);r.view_refresh_allowed_since_s=2.
    for i in range(4):
        f.sequence+=1;f.time_s=2.+i*.3
        assert not r.update_native(f,np.array([.28+i*.02,0,0]),[dict(mask=m,score=.99)])
    assert r.fix['time_s']==1.

def test_cropped_identity_does_not_acquire_new_complete_center(config):
    r,f,m=track(config);r.view_refresh_allowed_since_s=2.
    m[:,0]=True
    # The workarea mask intentionally strips tiny handle columns for a board;
    # use sink here so real horizontal clipping remains a clipping boundary.
    r.category='sink'
    for i in range(4):
        f.sequence+=1;f.time_s=2.+i*.3
        assert not r.update_native(f,np.array([.28,0,0]),[dict(mask=m,score=.99)])
    assert r.fix['time_s']==1.

def test_materialized_tiles_restore_independent_times_without_new_observation(policy):
    g=policy.grid;g.time=20.;tile=(1,1);ids=g._tile_ids(tile);f,h=int(ids[0]),int(ids[1])
    g.records={i:dict(source=SimpleNamespace(time_s=t),parts={tile:(np.array([f]),np.array([h]),np.array([.8]))})
               for i,t in enumerate([10.,10.1,10.3])}
    g._restore_materialized_temporal({tile})
    assert g.stable_free_at.ravel()[f]==pytest.approx(10.3) and g.stable_hit_at.ravel()[h]==pytest.approx(10.3)
    assert g.free_support.ravel()[f]==2 and g.hit_support.ravel()[h]==2
    assert g.local_hit_at.ravel()[h]==pytest.approx(10.3) and g.ever_hit_at.ravel()[h]==pytest.approx(10.3)
    assert g.hit_height_mask.ravel()[h]==(1<<g.height_bins)-1
    assert g.refresh_sources_total==0 and g.history_replays==0

def test_single_historical_source_does_not_become_longterm_free(policy):
    g=policy.grid;g.time=20.;tile=(1,1);f=int(g._tile_ids(tile)[0])
    g.records={0:dict(source=SimpleNamespace(time_s=10.),parts={tile:(np.array([f]),np.array([],int),np.array([]))})}
    g._restore_materialized_temporal({tile})
    assert not np.isfinite(g.stable_free_at.ravel()[f])
    assert not g.free_voxels().ravel()[f]

def test_restore_only_requested_tiles_and_dirty_stays_unknown(policy):
    g=policy.grid;g.time=20.;tile=(1,1);f=int(g._tile_ids(tile)[0]);other=int(g._tile_ids((2,2))[0])
    g.stable_free_at.ravel()[other]=19.
    g.records={i:dict(source=SimpleNamespace(time_s=t),parts={tile:(np.array([f]),np.array([],int),np.array([]))})
               for i,t in enumerate([10.,10.3])}
    g._restore_materialized_temporal({tile});g.dirty_mask.ravel()[f]=True
    assert not g.free_voxels().ravel()[f]
    assert not g.qualify_coarse([[f//g.size,f%g.size,0]])[0]
    assert g.free_voxels().ravel()[other] and g.stable_free_at.ravel()[other]==19.

def test_new_profile_disables_optional_loop_without_enabling_inertial_navigation(policy):
    assert policy.op['optional_task_loop_closure'] is False
    assert policy.config['development']['stage2_navigation']['slam']['tracking_loss_limit_s']==8.
    assert policy.op['raw_command_is_odometry'] is False

def test_actual_ray_tiles_survive_graph_correction_with_original_times(policy):
    from test_v3_incremental_handoff import Graph,frame
    g=policy.grid;graph=Graph();g.slam=graph
    g.camera=dict(g.camera,K=[[10.,0.,6.],[0.,10.,6.],[0.,0.,1.]])
    g.extrinsic=np.array([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,-1.,.5],[0.,0.,0.,1.]])
    for i in range(4):g.integrate(frame(i),np.array([.8,0.,0.]))
    graph.shift=np.array([.23,.06,.0]);graph.correction_revision=1;graph.anchor_id=1
    g._reset_geometry=lambda:pytest.fail('Whole-map reset is forbidden')
    g.integrate(frame(4),np.zeros(3))
    assert g.motion_ready() and g.geometry_epoch==1 and g.free_voxels().any()
    historical=np.isfinite(g.stable_free_at)&(g.stable_free_at<=.30001)
    assert historical.any() and g.free_voxels()[historical].any()
    assert g.height_history_complete and g.stats['full_history_replays']==0

def test_unmaterialized_corrected_tile_cannot_authorize_any_query(policy):
    from test_v3_incremental_handoff import Graph,frame
    g=policy.grid;graph=Graph();g.slam=graph
    g.incremental=dict(g.incremental,sources_per_frame=1)
    g.camera=dict(g.camera,K=[[10.,0.,6.],[0.,10.,6.],[0.,0.,1.]])
    g.extrinsic=np.eye(4)
    for i in range(6):g.integrate(frame(i),np.zeros(3))
    graph.shift=np.array([.2,0.,0.]);graph.correction_revision=1;graph.anchor_id=1
    g.integrate(frame(6),np.zeros(3))
    assert g.active_pending
    ij=np.argwhere(g.dirty_mask[:,:,0])
    assert not g.qualify_coarse(np.column_stack((ij,np.zeros(len(ij),int)))).any()
