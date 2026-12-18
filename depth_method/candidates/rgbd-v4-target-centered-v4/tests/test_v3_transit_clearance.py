"""Native-v13 boundary failure: reserve, braking, and forward reconnection."""
from types import SimpleNamespace
import json
import math
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy
from rgbd_v3.geometry import CircleMap
from rgbd_v3.transit_clearance import margin, enlarged, ReservedRoutes, reserved_lease, path_deviation
from rgbd_v3.motion import circle_lease_safe
from rgbd_v3.trajectory import transit_command


def wall():
    hit=np.zeros((160,160),bool)
    # Horizontal wall begins at y=.45, 10mm beyond the original circle.
    hit[:,89:]=True
    return CircleMap(np.ones_like(hit),hit,[-4.,-4.],.05,.44)


def checker():
    return SimpleNamespace(grid=SimpleNamespace(resolution=.05,config=dict(execution=dict(
        control_hz=30,command_lease_s=.2,max_command_delta_per_control=[.02,.06]))))


def test_margin_measures_closed_cell_edge_and_preserves_physical_radius():
    c=wall();before=c.blocked.copy()
    assert margin(c,[0,0,0])==pytest.approx(.01)
    assert c.clear([0,0])
    assert not enlarged(c,.015).clear([0,0])
    assert c.radius==.44 and np.array_equal(before,c.blocked)


def test_margin_unknown_and_outside_are_not_free():
    hit=np.zeros((100,100),bool);known=np.ones_like(hit);known[50,50]=False
    c=CircleMap(known,hit,[-2.5,-2.5],.05,.44)
    assert margin(c,[0,0])<0 and margin(c,[-3.,0])<0
    assert margin(c,[float('nan'),0])==-math.inf


def test_reserved_plan_does_not_silently_snap_goal():
    c=wall();r=ReservedRoutes(c,.015)
    assert r.plan([0,-.5],[1.,0]) is None


def test_reserve_connector_leaves_original_circle_clear_monotonically():
    c=wall();r=ReservedRoutes(c,.015);p=r.plan([0,0],[1.,-.5])
    assert p is not None and np.allclose(p[0],[0,0]) and np.allclose(p[-1],[1.,-.5])
    assert all(c.segment(a,b) for a,b in zip(p[:-1],p[1:]))
    values=[margin(c,q) for q in np.linspace(p[0],p[1],30)]
    assert min(np.diff(values))>=-1e-9 and values[-1]>=.015


def test_physical_circle_overlap_has_no_connector_exception():
    c=wall();r=ReservedRoutes(c,.015)
    assert r.plan([0,.02],[1.,-.5]) is None
    passed,d=reserved_lease(checker(),c,[0,.02,0],[0,0],[.03,0])
    assert not passed and d['reason']=='current_physical_circle_blocked'


def test_full_speed_parallel_to_wall_requires_tracking_reserve():
    c=wall();k=checker()
    assert circle_lease_safe(k,c,[0,0,0],[.15,0],[.15,0])
    passed,d=reserved_lease(k,c,[0,0,0],[.15,0],[.15,0])
    assert not passed and d['reason']=='brake_before_reserve_connector'


def test_small_reserve_does_not_authorize_slow_parallel_or_inward_motion():
    c=wall();k=checker()
    assert not reserved_lease(k,c,[0,0,0],[0,0],[.04,0])[0]
    assert not reserved_lease(k,c,[0,0,math.pi/2],[0,0],[.04,0])[0]


def test_slow_forward_outward_connector_is_allowed():
    passed,d=reserved_lease(checker(),wall(),[0,0,-math.pi/2],[0,0],[.04,0])
    assert passed and d['connector'] and d['connector_end_margin_m']>d['margin_m']


def test_reserve_recovery_does_not_authorize_reverse():
    assert not reserved_lease(checker(),wall(),[0,0,math.pi/2],[0,0],[-.03,0])[0]


def test_rotation_uses_original_circle_not_optional_translation_reserve():
    passed,d=reserved_lease(checker(),wall(),[0,0,0],[0,0],[0,.2])
    assert passed and d['required_reserve_m']==0


def test_open_space_keeps_original_fast_speed():
    assert reserved_lease(checker(),wall(),[0,-1,0],[.15,0],[.15,0])[0]


def test_large_applied_velocity_cannot_be_hidden_by_low_request():
    assert not reserved_lease(checker(),wall(),[0,0,-math.pi/2],[.15,0],[.04,0])[0]


def test_control_closes_lateral_error_faster_near_boundary():
    path=np.array([[0,0],[1,0]])
    normal,_=transit_command([.4,.02,0],path,lookahead=.30)
    close,_=transit_command([.4,.02,0],path,lookahead=.15)
    assert abs(close[1])>abs(normal[1]) and close[1]<0 and close[0]>0


def test_tracking_error_is_distance_to_finite_route():
    path=np.array([[0,0],[1,0],[1,1]])
    assert path_deviation([.5,.02,0],path)==pytest.approx(.02)
    assert path_deviation([1.02,.5,0],path)==pytest.approx(.02)


def test_small_off_route_error_brakes_before_original_six_cm_limit(policy):
    policy.transit_path=np.array([[0,0],[1,0]]);policy.transit_role='exploration'
    cmd=policy._travel(SimpleNamespace(time_s=2),np.array([.5,.02,0]),False)
    assert not cmd.any() and policy.transit_brake_pending and policy.transit_path is None


def test_replan_waits_for_actual_stopped_feedback(policy):
    policy.transit_brake_pending=True
    cmd=policy._travel(SimpleNamespace(time_s=2),np.zeros(3),False)
    assert not cmd.any() and policy.status=='v3_stop_before_clearance_replan'
    cmd=policy._travel(SimpleNamespace(time_s=2.1),np.zeros(3),True)
    assert not policy.transit_brake_pending and policy.transit_path is not None


def test_policy_rotates_without_consuming_extra_translation_reserve(policy):
    policy.grid.occupied[:,int(round((.45-policy.grid.origin[1])/policy.grid.resolution)):]=True
    policy.grid.revision+=1
    assert policy._reserved_lease(np.zeros(3),np.zeros(2),np.array([0.,.2]))


def test_operational_route_cache_tracks_new_obstacles(policy):
    first=policy._planning_circle()
    assert first is policy._planning_circle()
    cell=tuple(policy._refresh_circle().cell([.5,0]))
    policy.grid.occupied[cell]=True;policy.grid.revision+=1
    assert policy._planning_circle() is not first
    assert policy._planning_circle().plan([0,0],[1,0]) is None


def test_stage_three_rectangle_motion_does_not_use_transit_reserve(policy,monkeypatch):
    policy.stage=3;policy.phase='entry'
    monkeypatch.setattr(policy.checker,'certify_native_lease',lambda *a:True)
    monkeypatch.setattr(policy,'_reserved_lease',lambda *a:(_ for _ in ()).throw(AssertionError('transit guard used')))
    assert policy._lease_safe(np.zeros(3),np.zeros(2),np.array([.02,0]))


def test_segment_near_start_does_not_add_sample_spacing_to_body_radius():
    c=wall()
    assert c.segment([0,0],[0,-.2])
    assert c.segment([0,0],[1,0])


@pytest.mark.parametrize('a,b,expected',[
    ([-1.,.025],[1.,.025],False),
    ([-1.,-.31],[1.,-.31],True),
    ([-1.,-.30],[1.,-.30],False),
    ([.025,-1.],[.025,1.],False),
    ([-.4,-.4],[-.22,-.22],True),
    ([-.4,-.4],[-.2,-.2],False),
    ([-1.,-1.],[1.,1.],False),
    ([.4,-1.],[.4,1.],True),
])
def test_continuous_capsule_closed_rectangle_intersection(a,b,expected):
    hit=np.zeros((100,100),bool);hit[50,50]=True
    c=CircleMap(np.ones_like(hit),hit,[-2.5,-2.5],.05,.30)
    assert c.segment(a,b)==expected
    assert c.segment(b,a)==expected


def test_capsule_map_edges_and_zero_length_stay_blocked():
    c=wall()
    assert not c.segment([-3.7,-1],[-3.7,-2])
    assert not c.segment([0,.02],[0,.02])
    assert c.segment([0,-1],[0,-1])


def test_numpy_commands_produce_json_serializable_telemetry():
    for pose,command in [([0,-1,0],[.15,0]),([0,0,0],[0,.2]),([0,0,-math.pi/2],[.04,0])]:
        passed,diagnostic=reserved_lease(checker(),wall(),np.array(pose),np.zeros(2),np.array(command))
        assert passed
        assert json.loads(json.dumps(diagnostic))==diagnostic
