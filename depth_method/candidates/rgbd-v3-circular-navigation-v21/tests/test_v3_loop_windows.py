"""Normal loop coalescing cannot starve navigation or invent a free region."""
from types import SimpleNamespace
import numpy as np
from test_v3_bearing_and_pivot import policy
from test_v3_incremental_handoff import small_maps,frame
from rgbd_v3.loop_windows import LoopWindows


def test_stationary_repeated_graph_updates_do_not_rearm_a_window():
    w=LoopWindows()
    assert w.allow([0,0],[0,0],False)
    w.record(0,1)
    for _ in range(10):assert not w.allow([0,0],[0,0],False)
    assert w.window==0 and w.spent==0
    w.open('reached_observation_position')
    assert w.allow([0,0],[0,0],False)
    w.record(1,2)
    assert not w.allow([0,0],[0,0],False)


def test_normal_loops_require_stopped_feedback_and_no_committed_motion():
    w=LoopWindows()
    assert not w.allow([.02,0],[0,0],False)
    assert not w.allow([0,0],[0,.3],False)
    assert not w.allow([0,0],None,False)
    assert not w.allow([0,0],[0,0],True)
    assert w.allow([0,0],[0,0],False)


def test_external_relocalization_is_recorded_without_normal_loop_authority():
    w=LoopWindows();assert not w.allow([0,0],[0,0],True)
    w.record(0,1)
    assert w.events[-1]['normal_window'] is False
    assert w.diagnostics()['tracking_loss_recovery_unchanged']


def test_real_subgoal_completion_grants_one_new_observation_window(policy):
    policy.transit_role='exploration';policy.transit_path=np.array([[0.,0.],[.01,0.]])
    before=policy.loop_windows.window
    cmd=policy._travel(SimpleNamespace(time_s=2.,sequence=20),np.zeros(3),True)
    assert not cmd.any() and policy.status=='v3_observation_position_reached'
    assert policy.loop_windows.window==before+1


def test_prefetch_includes_far_planning_cells_without_authorizing_unknown_space(policy):
    _,maps=small_maps(policy);m=maps[0]
    far=m._bounds_tiles(np.array([3.,0.]),np.array([3.,0.]))
    m.dirty.update(far);m._sync_dirty_mask()
    m.request_focus([[0.,0.],[3.,0.]],.5)
    m.integrate(frame(0),np.zeros(3))
    assert far<=m.active_tiles and not m.active_pending
    for tile in far:assert not m.free_voxels().ravel()[m._tile_ids(tile)].any()


def test_goal_switch_drops_the_old_prefetch_focus(policy):
    policy.grid.request_focus([[3.,0.]])
    assert policy.grid.focus_tiles
    policy.reset_goal_observation('sink')
    assert not policy.grid.focus_tiles
