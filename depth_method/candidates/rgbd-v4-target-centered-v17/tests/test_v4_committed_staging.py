"""A changed route must not silently change an already committed destination."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest
from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.operable import OperablePolicy
from rgbd_v4.staging_plan import commit, resolve, reconnect, capture_extent, predicted_extent
import rgbd_v4.operable as module


@pytest.fixture
def policy(monkeypatch):
    for name in REMOVED_MODULES:monkeypatch.delitem(sys.modules,name,raising=False)
    c=load_nav3d(Path(module.__file__).parents[1]/'config/femto_depth_v4_target_centered_v17.json')
    p=OperablePolicy(c,'sink');p.stage=2;p.phase='transit';p.current_applied=np.zeros(2)
    p.grid.time=10.;p.grid.current_pose=np.zeros(3);p.grid.request_focus=lambda *a:None
    p.travel_history.record=lambda *a:None;p.entry_history.record=lambda *a:None
    p._waiting_for_pivot_reference=lambda *a:False;p._gate=lambda *a:True
    p.target.region={};p.target.fix=dict(time_s=10.,sequence=100,horizontal_complete=True)
    p.target.identity_seen_s=10.;p.target.center=lambda:np.array([1.2,.13,.85])
    p.target.latest_center=p.target.center
    p.odometry.source_pose=lambda a,pose:pose
    edge=dict(point=np.array([1.,0.]),normal=np.array([-1.,0.]),tangent=np.array([0.,-1.]),yaw=0.,confirmations=2,time_s=2.)
    p.edge.current=lambda:edge;p.edge_diagnostic=dict(edge,valid=True,yaw_error_rad=.04)
    p._refresh_circle=lambda:SimpleNamespace(clear=lambda *a:True,plan=lambda pose,point:np.array([pose[:2],point]))
    p._planning_circle=p._refresh_circle
    monkeypatch.setattr(module,'margin',lambda *a:1.)
    yield p
    p.shutdown()


def fix_goal(p):
    return commit(p,SimpleNamespace(time_s=10.),np.zeros(3),np.array([.5,.1]),np.array([.7,.1]),0.,{})


def test_soft_reconnection_keeps_goal_after_new_target_measurement(policy):
    original=fix_goal(policy)
    policy.target.latest_center=lambda:np.array([1.2,.35,.85])
    assert policy._select_dock(SimpleNamespace(time_s=11.),np.array([.1,.05,0.]))
    np.testing.assert_allclose(policy.transit_path[-1],original['center'])
    assert resolve(policy)['plan_id']==original['plan_id']
    assert policy.staging_plan_generation==1


def test_route_deviation_brakes_then_reconnects_same_endpoint(policy):
    original=fix_goal(policy)
    policy.transit_path=np.array([[0.,0.],[.5,.1]]);policy.transit_role='target'
    result=policy._travel(SimpleNamespace(sequence=101,time_s=10.1),np.array([.1,.12,0.]),True)
    assert not result.any() and policy.transit_path is None and policy.transit_brake_pending
    assert policy.committed_staging is not None and policy.recovery.pending is None
    policy._select_endpoint_dock=lambda *a:pytest.fail('reconnection must not reselect goal')
    assert policy._select_dock(SimpleNamespace(time_s=10.6),np.array([.1,.12,0.]))
    np.testing.assert_allclose(policy.transit_path[-1],original['center'])


def test_disconnected_route_holds_committed_goal_without_new_selection(policy):
    original=fix_goal(policy)
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda p:True,plan=lambda *a:None)
    policy._select_endpoint_dock=lambda *a:pytest.fail('temporary disconnection cannot move goal')
    assert not policy._select_dock(SimpleNamespace(time_s=11.),np.zeros(3))
    assert resolve(policy)['plan_id']==original['plan_id'] and policy.transit_path is None


def test_actual_new_obstacle_releases_goal_with_explicit_reason(policy):
    fix_goal(policy)
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda p:False)
    assert not reconnect(policy,SimpleNamespace(time_s=11.),np.zeros(3))
    assert policy.committed_staging is None
    assert policy.staging_plan_events[-1]['reason']=='current_map_blocks_committed_staging'


def test_goal_follows_anchor_correction_without_new_plan_or_source_time(policy):
    original=fix_goal(policy)
    policy.odometry.source_pose=lambda a,p:np.asarray(p)+[.1,.2,np.pi/2]
    result=resolve(policy)
    np.testing.assert_allclose(result['center'],[0.,.7],atol=1e-9)
    assert result['yaw']==pytest.approx(np.pi/2)
    assert result['plan_id']==original['plan_id'] and result['source_time_s']==10.


def test_temporary_viewpoint_is_separate_from_formal_staging(policy):
    original=fix_goal(policy)
    policy.view_correction=dict(point=[.5,.25],source_sequence=101,source_time_s=10.1)
    assert policy._select_dock(SimpleNamespace(time_s=11.),np.zeros(3))
    np.testing.assert_allclose(policy.transit_path[-1],[.5,.25])
    assert policy.observation_waypoint['purpose']=='complete_same_instance_view'
    assert resolve(policy)==original


def test_reset_next_target_does_not_reuse_old_commitment(policy):
    fix_goal(policy);policy.observation_waypoint=dict(center=[.4,.3])
    policy.reset_goal_observation('board')
    assert policy.committed_staging is None and policy.observation_waypoint is None
    assert policy.target.view_extent is None and not policy.staging_plan_events


def extent_track():
    rgb_from_base=np.array([[0.,-1.,0.,0.],[0.,0.,-1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])
    return SimpleNamespace(association_diagnostics=dict(accepted=True,horizontal_complete=True,
        bounds=[100,100,900,500],center_y=300.),source=dict(point=np.array([2.,0.,.8]),anchor=0,pose=np.zeros(3)),
        fix=dict(sequence=100,time_s=10.),rgb_from_base=rgb_from_base,
        adapter=SimpleNamespace(kr=np.array([[500.,0.,500.],[0.,500.,300.],[0.,0.,1.]])),
        config=dict(development=dict(rgb=dict(width=1000))),
        odometry=SimpleNamespace(source_pose=lambda a,p:p),view_extent=None)


def test_complete_mask_extent_uses_calibration_and_original_source():
    t=extent_track();capture_extent(t,SimpleNamespace(sequence=100,time_s=10.),np.zeros(3))
    result=predicted_extent(t,np.zeros(2),0.,.03)
    np.testing.assert_allclose(result['horizontal_bounds_fraction'],[.1005,.9005])
    assert result['fits'] and result['source_time_s']==10.
    assert result['prediction_only'] and not result['free_space_authority']


def test_close_staging_predicts_crop_even_when_centre_fits():
    t=extent_track();capture_extent(t,SimpleNamespace(sequence=100,time_s=10.),np.zeros(3))
    result=predicted_extent(t,np.array([1.,0.]),0.,.03)
    assert not result['fits'] and result['penalty']>0


def test_cropped_or_rejected_measurement_cannot_refresh_extent():
    t=extent_track();capture_extent(t,SimpleNamespace(sequence=100,time_s=10.),np.zeros(3))
    original=t.view_extent
    t.association_diagnostics.update(accepted=False,horizontal_complete=False)
    capture_extent(t,SimpleNamespace(sequence=110,time_s=11.),np.zeros(3))
    assert t.view_extent is original and original['time_s']==10.


def test_missing_extent_does_not_invent_visibility():
    t=extent_track();result=predicted_extent(t,np.zeros(2),0.,.03)
    assert not result['available'] and not result.get('fits',False)


def test_joint_selection_prefers_visible_staging_over_smaller_gap(policy,monkeypatch):
    import rgbd_v4.staging_plan as plans
    def visibility(track,point,yaw,border):
        fits=point[0]<.35
        return dict(available=True,fits=fits,penalty=0. if fits else .1)
    monkeypatch.setattr(plans,'predicted_extent',visibility)
    assert policy._select_endpoint_dock(SimpleNamespace(time_s=10.),np.zeros(3))
    assert resolve(policy)['center'][0]<.35
    assert resolve(policy)['view_prediction']['fits']
    front=max(b['center'][0]+b['size'][0]/2 for b in policy.config['robot']['collision_boxes_base'])
    assert policy.staging_gap_floor==pytest.approx(1.-front-resolve(policy)['center'][0])


def test_already_wide_staging_does_not_add_another_ten_centimetres(policy):
    fix_goal(policy);policy.staging_gap_floor=.5
    policy.clipped_view_observation=dict(sequence=100,time_s=10.,crop=dict(left=False,right=True),bounds=[350,0,1279,719])
    assert policy._select_clipped_view(SimpleNamespace(time_s=10.1),np.zeros(3),dict(point_base=[1.,0.,.8]),dict(observe_since_s=10.))
    assert policy.view_correction['outward_expansion_m']==0.
    assert policy.view_correction['point'][0]==pytest.approx(0.)


def test_combined_view_move_has_single_route_and_preserves_semantic_time(policy):
    fix_goal(policy)
    policy.staging_gap_floor=.4
    policy.clipped_view_observation=dict(sequence=100,time_s=10.,crop=dict(left=False,right=True),bounds=[350,0,1279,719])
    state=dict(observe_since_s=10.)
    live=dict(point_base=[1.,0.,.8])
    assert policy._select_clipped_view(SimpleNamespace(time_s=10.1),np.zeros(3),live,state)
    view=policy.view_correction
    assert view['combined_view_move'] and view['outward_expansion_m']==pytest.approx(.1)
    assert policy.staging_gap_floor==.5 and view['source_time_s']==10.
    assert not view['centre_was_measured'] and not view['free_space_authority']
    assert np.linalg.norm(np.array(view['point'])-policy.view_correction_origin)<=.24+1e-8
    assert resolve(policy)['plan_id']==1 and policy.observation_waypoint is not None


def test_blocked_combined_view_move_changes_neither_goal_nor_budget(policy):
    fix_goal(policy)
    policy.clipped_view_observation=dict(sequence=100,time_s=10.,crop=dict(left=False,right=True),bounds=[350,0,1279,719])
    policy._planning_circle=lambda:SimpleNamespace(clear=lambda *a:False)
    assert not policy._select_clipped_view(SimpleNamespace(time_s=10.1),np.zeros(3),dict(point_base=[1.,0.,.8]),dict(observe_since_s=10.))
    assert policy.staging_gap_floor==.4 and policy.recovery.attempts==0
    assert policy.view_correction is None and resolve(policy)['plan_id']==1


def test_new_staging_contract_is_explicit_and_does_not_relax_arrival(policy):
    assert policy.v4['arrival_protocol']=='workarea_front_aligned_v1'
    assert policy.v4['horizontal_center_tolerance']==.05
    assert policy.v4['collision_margin_m']==.04
    assert policy.v4['minimum_gap_m']==.15 and policy.v4['maximum_gap_m']==.30
    assert policy.op['completed_view_bridge_max_s']==24.
