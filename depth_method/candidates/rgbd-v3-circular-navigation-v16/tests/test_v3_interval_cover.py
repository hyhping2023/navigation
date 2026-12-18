"""The v15 measured 0.619mm reserve excess must permit a safe outward connector."""
import math
import numpy as np
import pytest
from test_v3_bearing_and_pivot import policy
from test_v3_transit_clearance import wall, checker
from rgbd_v3.transit_clearance import margin, ReservedRoutes, reserved_lease, translation_cover


@pytest.mark.parametrize('excess',[0., .0001, .00061880694, .04/60])
def test_outward_connector_covers_reserve_interval_gap(excess):
    pose=[0., -.005-excess, -math.pi/2]
    passed,d=reserved_lease(checker(),wall(),pose,[0.,0.],[.04,0.])
    assert passed and d['connector']
    assert d['control_interval_cover_m']==pytest.approx(.04/60)
    assert d['connector_end_margin_m']>=d['margin_m']+.0005


@pytest.mark.parametrize('yaw',[0.,math.pi/2])
def test_gap_does_not_allow_parallel_or_inward_translation(yaw):
    assert not reserved_lease(checker(),wall(),[0.,-.00561880694,yaw],[0.,0.],[.04,0.])[0]


def test_gap_requires_braking_from_previous_high_speed():
    passed,d=reserved_lease(checker(),wall(),[0.,-.00561880694,-math.pi/2],[.15,0.],[.04,0.])
    assert not passed and d['reason']=='brake_before_reserve_connector'


def test_gap_does_not_enable_reverse():
    assert not reserved_lease(checker(),wall(),[0.,-.00561880694,math.pi/2],[0.,0.],[-.04,0.])[0]


def test_above_cover_keeps_normal_reserve():
    passed,d=reserved_lease(checker(),wall(),[0.,-.006,0.],[0.,0.],[.04,0.])
    assert passed and not d['connector'] and d['required_reserve_m']==.015


def test_planner_cover_is_derived_from_configured_speed_and_frequency(policy):
    p=policy._planning_circle()
    expected=.015+max(policy.v3['transit_speed_m_s'],policy.v3['exploration_speed_m_s'])/(2*policy.config['execution']['control_hz'])
    assert p.reserve==pytest.approx(expected)
    assert policy.circle.radius==policy.radius
    assert translation_cover(60,.15,-.12)==pytest.approx(.00125)


def test_gap_route_connects_monotonically_to_full_control_cover():
    c=wall();start=np.array([0.,-.00561880694]);before=c.blocked.copy()
    route=ReservedRoutes(c,.015+translation_cover(30,.15)).plan(start,[1.,-.5])
    assert route is not None and np.array_equal(route[0],start)
    values=[margin(c,p) for p in np.linspace(route[0],route[1],30)]
    assert min(np.diff(values))>=-1e-9 and values[-1]>=.0175
    assert all(c.segment(a,b) for a,b in zip(route[:-1],route[1:]))
    assert np.array_equal(before,c.blocked) and c.radius==.44
