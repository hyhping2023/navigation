"""Recover measured motion and alternate routes without inventing free space."""
from types import SimpleNamespace
import copy
import numpy as np
import pytest
from test_v3_circular_navigation import config, policy
from test_v3_incremental_handoff import small_maps, frame as depth_frame
from test_v3_stopped_depth_recovery import recovery, step
from test_v3_earlier_return import example
from test_v3_transit_clearance import wall
from rgbd_v3.motion_consistency import MotionEvidence, within
from rgbd_v3.transit_following import ClearanceConnector
from rgbd_v3.transit_clearance import margin, reserved_lease
from rgbd_v3.return_trace import select_return, ReturnPlan
import rgbd_v3.return_trace as return_module


def fit(distance):return (np.eye(2),np.array([-distance,0.]),90,.001)


def feedback(slam):
    slam.native_reference=(np.empty((0,3)),None,1.,np.zeros(3))
    for t in (1.,1.1,1.2):slam.motion_evidence.record(t,[.08,0],[.08,0])
    return SimpleNamespace(time_s=1.2,sequence=12,depth_m=object())


def test_feedback_covers_rejected_frame_in_same_reference_interval(config):
    evidence=MotionEvidence(config['execution'])
    for t in (1.,1.1,1.2):evidence.record(t,[.08,0],[.08,0])
    e=evidence.envelope(1.,1.2)
    assert e['translation_m']==pytest.approx(.034)
    assert within(fit(.012),e) and not within(fit(.0716),e)
    assert not e['pose_from_feedback'] and not e['certified_error_bound']


@pytest.mark.parametrize('missing', ['first','last','gap','invalid'])
def test_missing_feedback_is_not_zero_motion(config,missing):
    evidence=MotionEvidence(config['execution'])
    for t in ([1.1,1.2] if missing=='first' else [1.,1.1] if missing=='last' else [1.,1.3] if missing=='gap' else [1.,1.1,1.2]):
        evidence.record(t,[.08,0],None if missing=='invalid' else [.08,0])
    assert not evidence.envelope(1.,1.3 if missing=='gap' else 1.2)['available']


def test_anomalous_flow_cannot_commit_without_depth(policy,monkeypatch):
    slam=policy.odometry;f=feedback(slam);old=slam.native_reference
    monkeypatch.setattr(slam,'depth_motion_fit',lambda depth:None)
    value,reason=slam.validate_native_motion(f,fit(.0716),'native_rgbd_flow_measured_se2',.2)
    assert value is None and slam.motion_recovery_pending
    assert slam.native_reference is old and np.array_equal(slam.pose,np.zeros(3))
    assert reason=='v3_motion_proposal_requires_stopped_recovery'


def test_measured_dense_motion_can_replace_anomalous_flow(policy,monkeypatch):
    slam=policy.odometry;f=feedback(slam)
    monkeypatch.setattr(slam,'depth_motion_fit',lambda depth:fit(.012))
    result,reason=slam.validate_native_motion(f,fit(.0716),'native_rgbd_flow_measured_se2',.2)
    assert result[1][0]==-.012 and reason=='v3_depth_corroborated_motion'
    assert not slam.motion_recovery_pending


def test_reacquisition_is_corroborated_even_when_small(policy,monkeypatch):
    slam=policy.odometry;f=feedback(slam);slam.loss_since=1.1
    monkeypatch.setattr(slam,'depth_motion_fit',lambda depth:None)
    assert slam.validate_native_motion(f,fit(.01),'native_rgbd_flow_measured_se2',.2)[0] is None


def test_consistent_motion_keeps_fast_path(policy,monkeypatch):
    slam=policy.odometry;f=feedback(slam)
    monkeypatch.setattr(slam,'depth_motion_fit',lambda depth:pytest.fail('Unnecessary dense recovery'))
    assert slam.validate_native_motion(f,fit(.012),'native_joint_sparse_dense_se2',.2)[0][1][0]==-.012


def test_two_depth_observations_emit_current_pose_event_without_history_shift(recovery):
    slam,stored=recovery
    assert not step(slam,.9).tracked
    assert step(slam,1.).tracked
    assert slam.pose_recovery_revision==1
    event=slam.pose_recovery_event
    assert not event['historical_anchors_changed'] and event['reference_time_s']==0.
    assert not event['source_age_refreshed'] and stored==[1.]


def test_recovery_revision_blocks_motion_until_map_integrates_it(policy):
    policy.odometry.pose_recovery_revision=1
    assert not policy.grid.motion_ready()
    assert not policy._gate(np.zeros(3),np.array([.03,0.]))


def test_pending_proposal_blocks_nonzero_native_lease(policy):
    policy.odometry.motion_recovery_pending=True
    assert not policy._lease_safe(np.zeros(3),np.zeros(2),np.array([0.,.1]))


def test_current_pose_recovery_keeps_old_endpoint_provenance(policy):
    graph,maps=small_maps(policy);m=maps[0]
    m.integrate(depth_frame(1),np.zeros(3))
    old=copy.deepcopy(m.records[1]);graph.pose_recovery_revision=1
    assert not m.motion_ready()
    m.integrate(depth_frame(2),np.array([.02,0.,0.]))
    assert m.motion_ready() and m.applied_pose_recovery_revision==1
    assert m.geometry_epoch==0 and m.correction_events==0
    assert np.array_equal(m.records[1]['corrected'],old['corrected'])
    assert m.records[1]['source'].time_s==old['source'].time_s


def reject(policy,i,destination=np.array([.6,0.,0.])):
    return policy.frontal._route_rejected(policy,SimpleNamespace(time_s=2.+i*.1,sequence=20+i),
                                         np.zeros(3),destination,'tracking_reserve_or_connector_blocked')


def test_three_rejections_leave_same_observation_route(policy):
    f=policy.frontal;f.active=True;f.state='view_route';f.view_attempts=1
    for i in range(3):assert not reject(policy,i)[0].any()
    assert f.state=='route_recovery'
    f._recover_route(policy,SimpleNamespace(time_s=2.3),np.zeros(3),True)
    assert f.state=='view_select' and f.route_recoveries==1 and f.prefer_current_view
    assert f.view_attempts==1


def test_repeated_same_frame_does_not_exhaust_route_budget(policy):
    f=policy.frontal;f.state='view_route'
    for _ in range(5):reject(policy,0)
    assert f.state=='view_route' and f.route_failure['count']==1


def test_route_recovery_waits_for_actual_stop(policy):
    f=policy.frontal;f.state='view_route';f.active=True
    for i in range(3):reject(policy,i)
    f._recover_route(policy,SimpleNamespace(time_s=2.3),np.zeros(3),False)
    assert f.state=='route_recovery' and f.route_recoveries==0


def test_view_budget_is_not_reset_by_route_failure(policy):
    f=policy.frontal;f.state='view_route';f.view_attempts=2
    for i in range(3):reject(policy,i)
    f._recover_route(policy,SimpleNamespace(time_s=2.3),np.zeros(3),True)
    assert f.state=='route_recovery' and f.view_attempts==2
    assert policy.status=='v3_frontal_observation_routes_exhausted'


def test_blocked_recovery_does_not_reset_zero_timer_or_clear_occupancy(policy):
    f=policy.frontal;f.state='view_route';policy.zero_since=1.
    before=policy.grid.occupied.copy()
    for i in range(3):reject(policy,i)
    f._recover_route(policy,SimpleNamespace(time_s=2.3),np.zeros(3),True)
    assert policy.zero_since==1. and np.array_equal(before,policy.grid.occupied)


def test_unrelated_map_revision_does_not_reset_route_rejections(policy):
    f=policy.frontal;f.state='view_route'
    for i in range(3):
        policy.grid.revision+=1;reject(policy,i)
    assert f.state=='route_recovery'


def test_submillimeter_connector_speed_respects_control_cover(policy):
    connector=ClearanceConnector([.12,0.],policy.v3['clearance_following'])
    command,done=connector.command(np.zeros(3),True,.0002,.0175)
    assert 0<command[0]<=.006 and command[0]/(2*30)<.0002
    assert not done


def test_zero_clearance_connector_does_not_request_translation(policy):
    connector=ClearanceConnector([.12,0.],policy.v3['clearance_following'])
    assert connector.command(np.zeros(3),True,0.,.0175)[0][0]==0.


def test_return_prefers_executed_point_with_departure_prefix(monkeypatch):
    h,e,s,cfg=example();cfg.update(departure_prefix_m=.25,departure_reserve_m=.0175)
    monkeypatch.setattr(return_module,'path_clear',lambda *a:True)
    monkeypatch.setattr(return_module,'departure_prefix',lambda circle,p,settings,heading=None:
                        dict(length_m=.25) if p[1]<-.15 else None)
    result,d=select_return(h,e,s,wall(),None,cfg)
    assert isinstance(result,ReturnPlan) and result.current(s)[1][1]==pytest.approx(-.2)
    assert d['departure_prefix']['length_m']==.25


def test_unavailable_departure_does_not_invent_longer_reverse(monkeypatch):
    h,e,s,cfg=example();cfg.update(departure_prefix_m=.25,departure_reserve_m=.0175)
    monkeypatch.setattr(return_module,'path_clear',lambda *a:True)
    monkeypatch.setattr(return_module,'departure_prefix',lambda *a:None)
    result,d=select_return(h,e,s,wall(),None,cfg)
    assert result.current(s)[1][1]==pytest.approx(-.1)
    assert d['departure_preference_unavailable'] and d['total_exit_length_m']<=.8
