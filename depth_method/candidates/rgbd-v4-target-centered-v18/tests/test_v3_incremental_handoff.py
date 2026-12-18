"""Corrected ray evidence, bounded handoff and immutable return identities."""
import copy
import math
from types import SimpleNamespace
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy, hints
from test_v3_earlier_return import example
from rgbd_v3.incremental_map import IncrementalRayMap
from rgbd_v3.return_trace import ReturnPlan
from rgbd_v2.full_height_map import FullHeightMap


class Graph:
    correction_revision=0;anchor_id=0
    shift=np.zeros(3)
    def source_pose(self,anchor,pose):return np.asarray(pose)+(self.shift if anchor==0 else 0)


def small_maps(policy):
    graph=Graph();cfg=copy.deepcopy(policy.config)
    cfg['development']['stage2_navigation']['v3']['incremental_map']['sources_per_frame']=2
    maps=[IncrementalRayMap(cfg,graph),FullHeightMap(cfg,graph)]
    for m in maps:
        m.camera=dict(m.camera,K=[[10.,0.,6.],[0.,10.,6.],[0.,0.,1.]])
        m.extrinsic=np.eye(4)
    return graph,maps


def frame(i,depth=.5):
    return SimpleNamespace(depth_m=np.full((12,12),depth,np.float32),sequence=i,time_s=i*.1)


def test_no_correction_preserves_original_all_pixel_map(policy):
    _,maps=small_maps(policy)
    for i in range(4):
        for m in maps:m.integrate(frame(i),np.array([i*.02,0.,0.]))
        assert np.array_equal(maps[0].free_voxels(),maps[1].free_voxels())
        assert np.array_equal(maps[0].occupied,maps[1].occupied)
    assert maps[0].stats['full_history_replays']==0


def test_graph_correction_relocates_hits_and_removes_old_footprint(policy):
    graph,maps=small_maps(policy)
    for i in range(4):
        for m in maps:m.integrate(frame(i),np.zeros(3))
    graph.shift=np.array([.23,.06,.0]);graph.correction_revision=1;graph.anchor_id=1
    maps[0]._reset_geometry=lambda:pytest.fail('Whole map reset is forbidden')
    for i in range(4,8):
        for m in maps:m.integrate(frame(i),np.zeros(3))
    a,b=maps
    assert not a.active_pending
    assert np.array_equal(a.free_voxels(),b.free_voxels())
    assert np.array_equal(a.occupied,b.occupied)
    assert a.stats['map_rebuilds']==0 and a.stats['map_correction_events']==1


def test_dirty_tiles_are_unknown_until_every_old_obstacle_source_is_refreshed(policy):
    graph,maps=small_maps(policy);m=maps[0]
    for i in range(6):m.integrate(frame(i),np.zeros(3))
    graph.shift=np.array([.2,0.,0.]);graph.correction_revision=1;graph.anchor_id=1
    m.integrate(frame(6),np.zeros(3))
    assert m.active_pending and m.stats['corrected_sources_this_frame']==2
    for tile in m.dirty:
        assert not m.free_voxels().ravel()[m._tile_ids(tile)].any()


def test_original_source_times_survive_reprojection(policy):
    graph,maps=small_maps(policy);m=maps[0]
    for i in range(3):m.integrate(frame(i),np.zeros(3))
    before=[s.time_s for s in m.sources]
    graph.shift=np.array([.1,0.,0.]);graph.correction_revision=1;graph.anchor_id=1
    m.integrate(frame(3),np.zeros(3));m.integrate(frame(4),np.zeros(3))
    assert [s.time_s for s in m.sources[:3]]==before
    assert m.stats['corrected_sources_this_frame']<=2


@pytest.mark.parametrize('yaw',[.17,-.31,math.pi/2])
def test_rotated_corrected_tile_matches_original_ray_raster(policy,yaw):
    graph,maps=small_maps(policy)
    for i in range(3):
        for m in maps:m.integrate(frame(i),np.array([.03,.02,.1]))
    graph.shift=np.array([.11,.03,yaw]);graph.correction_revision=1;graph.anchor_id=1
    for i in range(3,7):
        for m in maps:m.integrate(frame(i),np.zeros(3))
    a,b=maps
    assert not a.active_pending
    assert np.array_equal(a.free_voxels(),b.free_voxels())
    assert np.array_equal(a.occupied,b.occupied)


def test_expired_sources_are_removed_without_refreshing_their_times(policy):
    _,maps=small_maps(policy);m=maps[0];m.evidence=dict(m.evidence,structure_max_age_s=.15)
    for i in range(5):m.integrate(frame(i),np.zeros(3))
    assert [s.sequence for s in m.sources]==[3,4]
    assert set(m.records)=={3,4}


def test_corrected_source_is_projected_once_across_adjacent_tiles(policy,monkeypatch):
    graph,maps=small_maps(policy);m=maps[0];m.integrate(frame(0),np.zeros(3))
    graph.shift=np.array([.23,0.,0.]);graph.correction_revision=1;m._invalidate()
    record=m.records[0];tiles=list(record['footprint']);assert len(tiles)>1
    m._project_region(record,{tiles[0]})
    assert record['ready']==record['footprint']
    monkeypatch.setattr(m,'_source_projection',lambda *a:pytest.fail('Corrected source must be reused'))
    m._project_region(record,{tiles[-1]})


def test_floor_endpoint_never_becomes_a_height_band_obstacle(policy):
    _,maps=small_maps(policy)
    for m in maps:
        m.extrinsic=np.array([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,-1.,.5],[0.,0.,0.,1.]])
        m.integrate(frame(0),np.zeros(3))
        assert not m.occupied.any() and m.free_voxels().any()


def test_handoff_faces_measured_target_before_opposite_exploration(policy):
    policy.leg=1;hints(policy,now=1.,yaw=-.6)
    policy.transit_role='exploration';policy.transit_path=np.array([[0.,0.],[-1.,0.]])
    policy.current_applied=np.zeros(2);policy._gate=lambda *a:True
    cmd=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert cmd[0]==0 and cmd[1]<0
    assert policy.status=='v3_handoff_face_detected_target' and policy.transit_path is None
    assert policy.target.fix is None and not policy.grid.occupied.any()


def test_handoff_waits_for_original_stopped_pivot_reference(policy):
    policy.leg=1;hints(policy,yaw=-.5);policy.current_applied=np.zeros(2)
    policy.odometry.navigation_pivot_diagnostic=dict(enabled=False)
    cmd=policy.target_handoff.command(policy,SimpleNamespace(time_s=2.),np.zeros(3),True)
    assert not cmd.any() and policy.status=='v3_wait_for_settled_pivot_reference'


def test_handoff_preserves_next_target_bearings_after_exit(policy):
    policy.category='sink';policy.leg=1;hints(policy,category='sink')
    policy.dock_plan=SimpleNamespace(identifier='a'*64)
    policy._complete_exit()
    views=policy.bearing_guide.recent(2.,'sink',policy.epoch,policy.odometry)
    assert len(views)==2 and policy.return_completed['trajectory_id']=='a'*64
    assert policy.stage==2 and policy.dock_plan is None


def test_handoff_is_bounded_and_old_task_bearings_are_ignored(policy):
    h=policy.target_handoff;policy.current_applied=np.zeros(2);policy._gate=lambda *a:True
    hints(policy,yaw=.5,epoch='old')
    assert h.command(policy,SimpleNamespace(time_s=2.),np.zeros(3),True) is None
    hints(policy,yaw=.5)
    assert h.command(policy,SimpleNamespace(time_s=2.),np.zeros(3),True)[1]>0
    assert h.command(policy,SimpleNamespace(time_s=15.),np.zeros(3),True) is None
    assert h.reason=='bounded_handoff_budget_exhausted'


def test_bearing_route_rejection_records_no_free_space_authority(policy):
    hints(policy);policy.grid.occupied[policy.grid.cells([[.5,0]])[0,0],:,0]=True
    policy.grid.revision+=1
    assert not policy._select_bearing_observation(SimpleNamespace(time_s=2.),np.zeros(3))
    d=policy.bearing_selection_diagnostic
    assert d['ranked_candidates']>=1 and d['rejected'] and d['selected'] is None


def test_return_point_keeps_source_identity_through_loop_correction():
    h,entry,slam,_=example();plan=ReturnPlan(entry,h.frozen,'b'*64)
    plan.current(slam)
    slam.source_pose=lambda a,q:np.asarray(q)+np.array([.006,0.,0.])
    _,end=plan.current(slam);d=plan.reanchor_diagnostic
    assert plan.identifier=='b'*64 and d['source_sequence']==h.frozen[0]['sequence']
    assert not d['selected_again'] and d['maximum_step_m']==pytest.approx(.006)
    assert end[0]==pytest.approx(.006)


@pytest.mark.parametrize('warmup,revision,expected',[(False,'rgbd-v3-circular-navigation-dev-v18',120.),
    (True,'rgbd-v3-circular-navigation-dev-v18',240.),(True,'rgbd-v3-circular-navigation-dev-v17',120.)])
def test_extended_budget_only_for_authorized_multi_goal(warmup,revision,expected,monkeypatch):
    from pathlib import Path
    import importlib.util
    from rgbd_v3 import configuration
    p=Path(configuration.__file__).parents[1]/'scripts/synchronous_scene_evaluation.py'
    monkeypatch.syspath_prepend(str(p.parent))
    spec=importlib.util.spec_from_file_location('v18_budget_test',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.navigation_budget(dict(selected_version=revision),[dict(id='case',warmup_required=warmup)])=={'case':expected}
