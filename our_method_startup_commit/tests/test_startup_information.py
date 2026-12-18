"""Recorded C1 gaps, original native gates, and bounded planning work."""
import json
import time

import numpy as np
import pytest

from rgbnav.curvature_map import advance
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_information import StartupInformation, body_gaps
from rgbnav.startup_observation import StartupObservation
from rgbnav.startup_route import StartupRoute
from rgbnav.startup_route_edges import StartupRouteEdges
from test_startup_escape import recorded_escape_grid, config
from test_practical_motion import free_grid


def observer_fixture(name='startup127_reobserve'):
    g,p=recorded_escape_grid(name);c=StartupEgressChecker(g,[0.,0.]);o=StartupObservation(g.config)
    o.initial_rotation_safe=False;o.activate(p,g.time);o.turn_actions=2;o.translation_actions=1
    o.reverse_actions=1;o.reverse_distance=.022;o.route_last_sign=-1.
    return g,p,c,o


def test_exact_rear_gap_is_a_piece_of_unproven_future_body_and_does_not_change_map():
    g,p,c,o=observer_fixture();before=g.seen.copy(),g.log_odds.copy()
    gap=StartupInformation(o,c,p,np.zeros(2),.5)
    assert gap.polygons and gap.probe_distance<0 and gap.weights.sum()>0
    assert not c.known_body([advance(p,[gap.probe_distance,0.],1.)]).all()
    assert all(v.time<=g.time for v in g.ray_refinement.history)
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_targeted_gap_selects_a_safe_information_action_without_changing_budget_or_space():
    g,p,c,o=observer_fixture('startup127_progressive');before=g.seen.copy(),g.log_odds.copy()
    assert o.select(c,p,np.zeros(2),.5)
    d=o.decision;assert d['policy']=='targeted_body_gap_joint_observation_and_motion'
    assert d['chosen']['gap_gain']>0 and d['chosen']['safe']
    assert o.kind=='turn' and o.turn_actions==3 and o.translation_actions==1 and o.reverse_actions==1
    cmd=o.choose_command(c,p,np.zeros(2),.5)
    assert cmd is not None and leased_motion_safe(c,p,np.zeros(2),cmd)
    assert c.motion(p,[0.,o.sign*o.length],1.)
    json.dumps(d)  # Transport must not receive NumPy scalars in gap geometry.
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_close_old_view_is_a_cost_and_can_still_supply_the_missing_independent_evidence():
    g,p,c,o=observer_fixture('startup127_progressive')
    o.translation_actions=4
    o.observed_views=[advance(p,[0.,a],1.) for a in np.arange(-.36,.361,.03)]
    assert o.select(c,p,np.zeros(2),.5)
    assert o.decision['chosen']['repeated_view'] and o.decision['chosen']['gap_gain']>0
    cmd=o.choose_command(c,p,np.zeros(2),.5)
    assert leased_motion_safe(c,p,np.zeros(2),cmd)


def test_turning_in_place_cannot_create_rotation_coverage_by_changing_the_sample_phase(monkeypatch):
    g,p,c,o=observer_fixture('startup127_progressive');o.translation_actions=4
    helper=StartupInformation(o,c,p,np.zeros(2),.5);monkeypatch.setattr(helper,'visible',lambda pose:0.)
    assert not helper.select()
    assert all(x.get('rejection')=='no_targeted_observation_or_clearance_progress'
               for x in o.decision['candidates'])


def test_view_at_geometry_boundary_is_not_scored_beyond_native_replanning_reserve(monkeypatch):
    g,p,c,o=observer_fixture();o.translation_actions=4
    assert c.motion(p,[0.,-.06],1.) and not c.motion(p,[0.,-.095],1.)
    helper=StartupInformation(o,c,p,np.zeros(2),.5)
    monkeypatch.setattr(helper,'visible',lambda q:float(q[2]<p[2]-.04))
    assert not helper.select()


def test_targeted_selector_keeps_all_original_action_and_angular_budgets():
    g,p,c,o=observer_fixture();o.turn_actions=6;o.translation_actions=4
    assert not o.select(c,p,np.zeros(2),.5)
    assert o.turn_actions==6 and o.translation_actions==4
    o.turn_actions=2;o.turn_travel=1.59
    assert not o.select(c,p,np.zeros(2),.5)


def test_short_move_can_be_chosen_for_a_currently_certified_second_view(monkeypatch):
    g,p,c,o=observer_fixture();helper=StartupInformation(o,c,p,np.zeros(2),.5)
    def future_information(q):
        return float(np.linalg.norm(q[:2]-p[:2])>.02 and abs(q[2]-p[2])>.1)
    monkeypatch.setattr(helper,'visible',future_information)
    assert helper.select();chosen=o.decision['chosen']
    assert o.kind=='translation' and 'lookahead_turn_rad' in chosen
    end=advance(p,[o.sign*o.length,0.],1.)
    assert c.motion(p,[o.sign*o.length,0.],1.)
    assert c.motion(end,[0.,chosen['lookahead_turn_rad']],1.)
    assert leased_motion_safe(c,p,np.zeros(2),o.choose_command(c,p,np.zeros(2),.5))


@pytest.mark.parametrize('fixture',['startup049_escape','startup127_reobserve','startup112_fine_connection'])
def test_batched_edges_equal_the_original_endpoint_and_full_sweep_queries(fixture):
    g,p=recorded_escape_grid(fixture);c=StartupEgressChecker(g,[0.,0.]);edges=StartupRouteEdges(c)
    primitives=[(d,a) for d in (.025,-.02) for a in (0.,-.1,.1,-.2,.2)]+[(0.,-.18),(0.,.18)]
    expected=[c.batch_poses([advance(p,e,1.)]).all() and c.motion(p,e,1.) for e in primitives]
    actual=edges.motions(p,primitives);assert np.array_equal(actual,expected)
    tested=edges.tested_poses
    assert np.array_equal(edges.motions(p,primitives),actual) and edges.tested_poses==tested
    assert edges.cache_hits>0


def test_failed_route_is_not_repeated_without_new_pose_or_delayed_map_progress():
    g=free_grid(config());c=StartupEgressChecker(g,[0.,0.]);o=StartupObservation(g.config)
    o.last_route_pose=np.zeros(3);o.last_route_time=10.;o.last_route_map=o.route_map_signature(c)
    assert not o.route_search_due(c,np.zeros(3),10.4,20.)
    assert o.route_search_due(c,np.array([.01,0.,0.]),10.5,20.)
    assert o.route_search_due(c,np.array([0.,0.,.06]),10.5,20.)
    g.log_odds[tuple(g.cells([.4,.4]))]=3.;updated=StartupEgressChecker(g,[0.,0.])
    assert not o.route_search_due(updated,np.zeros(3),11.,20.)
    assert o.route_search_due(updated,np.zeros(3),12.1,20.)
    assert not o.route_search_due(updated,np.array([.1,0.,0.]),12.2,10.6)


def test_expired_search_budget_never_returns_a_partly_certified_route():
    g,p,c,o=observer_fixture();r=StartupRoute(g.config)
    assert r.spatial_plan(c,p,.5,.2,deadline=time.monotonic()-1.) is None


def test_difficult_early_connection_retains_fine_search_work_without_unsafe_fallback_moves():
    from rgbnav.arc_planner import checked_arc_prefix
    g,p=recorded_escape_grid('startup112_early_budget');c=StartupEgressChecker(g,[0.,0.]);r=StartupRoute(g.config)
    path=r.plan(c,p,.575,.2,time_left=13.)
    assert path is not None,r.info
    assert r.info['estimated_execution_s']<=13. and checked_arc_prefix(c,path)[1] is None
    assert c.rotation_clear(path[-1,:2]) and r.info['reverse_length_m']<=.2


def test_interrupted_fine_route_keeps_its_goal_instead_of_admitting_a_weak_intermediate_circle():
    from rgbnav.arc_planner import checked_arc_prefix
    g,p=recorded_escape_grid('startup112_interrupted_goal');c=StartupEgressChecker(g,[0.,0.])
    with np.load(__import__('pathlib').Path(__file__).parent/'fixtures/recorded_maps/startup112_interrupted_goal/map.npz') as data:
        goal=data['path_se2'][-1,:2].copy()
    assert c.rotation_clear(p[:2]) and c.rotation_clear(goal) and np.linalg.norm(goal-p[:2])>.1
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(p,g.time)
    o.stage='observation_plan';o.committed_rotation_goal=goal.copy()
    o.turn_actions=2;o.translation_actions=3;o.reverse_actions=1;o.reverse_distance=.07;o.route_last_sign=-1.
    command,why=o.step(c,p,np.zeros(2),g.time,g.time,True,.4,17.1)
    assert not command.any() and why=='startup_escape_route_ready' and not o.ready
    assert np.array_equal(o.committed_rotation_goal,goal)
    assert np.linalg.norm(o.route.path[-1,:2]-goal)<.01 and checked_arc_prefix(c,o.route.path)[1] is None
    assert o.route.info['estimated_execution_s']<=6.6 and o.route.info['goal_candidates']==1


def test_reached_committed_goal_can_handover_after_current_circle_revalidation():
    g=free_grid(config());c=StartupEgressChecker(g,[0.,0.]);o=StartupObservation(g.config)
    p=np.array([.1,.1,0.]);o.initial_rotation_safe=False;o.activate(p,1.)
    o.stage='observation_plan';o.committed_rotation_goal=p[:2].copy()
    _,why=o.step(c,p,np.zeros(2),1.,1.,True,.4,20.)
    assert why=='startup_observation_rotation_site_ready' and o.ready and o.committed_rotation_goal is None


def test_committed_goal_never_reuses_an_obsolete_full_rotation_certificate():
    g,p,c,o=observer_fixture();goal=p[:2]+[.1,.1];g.log_odds[tuple(g.cells(goal))]=3.
    r=StartupRoute(g.config)
    assert r.plan(StartupEgressChecker(g,[0.,0.]),p,.4,.13,time_left=6.6,preferred_goal=goal) is None
    assert r.info['reason']=='committed_goal_requires_current_C1_recertification'


def test_goal_arrival_uses_the_accepted_reconnection_endpoint_after_stopped_scan():
    from pathlib import Path
    g,p=recorded_escape_grid('startup112_goal_arrival');c=StartupEgressChecker(g,[0.,0.])
    with np.load(Path(__file__).parent/'fixtures/recorded_maps/startup112_goal_arrival/map.npz') as data:
        goal=data['committed_goal'].copy();endpoint=data['path_se2'][-1,:2].copy()
    assert np.linalg.norm(p[:2]-goal)>.02 and np.linalg.norm(p[:2]-endpoint)<.02
    assert np.linalg.norm(endpoint-goal)<.01 and c.rotation_clear(p[:2])
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(p,g.time)
    o.stage='observation_plan';o.committed_rotation_goal=goal;o.committed_rotation_endpoint=endpoint
    o.turn_actions=2;o.translation_actions=4
    _,why=o.step(c,p,np.zeros(2),g.time,g.time,True,.28,10.6)
    assert why=='startup_observation_rotation_site_ready' and o.ready
    assert o.turn_actions==2 and o.translation_actions==4
    assert o.committed_rotation_goal is None and o.committed_rotation_endpoint is None


def test_reconnection_endpoint_cannot_drift_away_from_the_retained_goal():
    g,p,c,o=observer_fixture();o.committed_rotation_goal=p[:2]+[.1,0.]
    o.committed_rotation_endpoint=p[:2].copy()
    assert o.rotation_goal_pending(p)


def panorama_fixture():
    from types import SimpleNamespace
    from rgbnav.startup_survey import StartupSurvey
    survey=StartupSurvey(config());survey.observation.initial_rotation_safe=False
    nav=SimpleNamespace(commanded_distance_m=.2,covered=np.zeros(12,bool),scan_start=0.,scan_travel=0.,
        _survey_net_angle=0.,_survey_last_yaw=None,_survey_coverage_count=0,_survey_coverage_progress_time=0.)
    survey.admit_panorama(nav,np.zeros(3),1.)
    for i,yaw in enumerate(np.arange(0.,3.11,.1)):survey.record_heading(nav,np.array([0.,0.,yaw]),1.+i*.2)
    return survey,nav


def test_same_station_stopped_resume_preserves_real_heading_coverage_and_braking_tail():
    survey,nav=panorama_fixture();covered=nav.covered.copy();net=nav._survey_net_angle
    assert survey.admit_panorama(nav,np.array([.005,-.005,3.13]),8.)
    assert nav._survey_net_angle==pytest.approx(net+.03) and np.all(nav.covered>=covered)
    assert survey.panorama_resumptions==1


@pytest.mark.parametrize('change',['translation','map_station_shift','new_peek'])
def test_relocated_or_recovery_peek_panorama_starts_a_new_certificate(change):
    survey,nav=panorama_fixture();pose=np.array([0.,0.,3.13])
    if change=='translation':nav.commanded_distance_m+=.005
    elif change=='map_station_shift':pose[0]=.021
    else:survey.observation.turn_actions+=1
    assert not survey.admit_panorama(nav,pose,8.)
    assert not nav.covered.any() and nav._survey_net_angle==0. and nav._survey_last_yaw is None


@pytest.mark.parametrize('key,value',[('preserve_station_panorama',1),('panorama_speed_rad_s',1.01),
                                    ('panorama_speed_rad_s',float('nan'))])
def test_panorama_optimization_cannot_exceed_execution_limits(tmp_path,key,value):
    from rgbnav.contracts import load_config
    cfg=config();cfg['startup_active_observation'][key]=value;p=tmp_path/'bad_panorama.json'
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):load_config(p)


@pytest.mark.parametrize('fixture',['startup049_reached','startup112_fine_connection'])
def test_negative_rotation_prefilter_is_equivalent_to_the_complete_original_sweep(fixture):
    g,p=recorded_escape_grid(fixture);c=StartupEgressChecker(g,[0.,0.])
    count=int(np.ceil(2*np.pi/.03))+1
    for xy in [p[:2],p[:2]+[.025,0.]]:
        poses=np.column_stack((np.tile(xy,(count,1)),np.linspace(-np.pi,np.pi,count)))
        assert c.rotation_clear(xy)==bool(c.batch_poses(poses,kind='turn').all())


@pytest.mark.parametrize('key,value',[('targeted_observation',1),('efficient_route_search',1),
                                    ('route_wall_limit_s',float('inf')),('route_wall_limit_s',0.)])
def test_observation_and_work_limits_are_explicit_and_bounded(tmp_path,key,value):
    from rgbnav.contracts import load_config
    cfg=config();cfg['startup_active_observation'][key]=value;p=tmp_path/'invalid.json';p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):load_config(p)
