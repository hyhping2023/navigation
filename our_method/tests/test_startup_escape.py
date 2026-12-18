"""Escape planning must act before unknown-boundary braking becomes impossible."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rgbnav.contracts import load_config
from rgbnav.curvature_map import ArcChecker
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_observation import StartupObservation
from test_practical_motion import free_grid


def config():
    return load_config(Path(__file__).parents[1] / 'config/method_r16_startup_escape.json')


def ego_view(grid, pose):
    cs, sn = np.cos(pose[2]), np.sin(pose[2])
    view = SimpleNamespace(pose=pose, rotation=np.array([[cs, -sn], [sn, cs]]),
        time=grid.time, polygon_free=lambda polygon: False)
    grid.ray_refinement = SimpleNamespace(current=view, prior=lambda: None)


def test_exact_current_ego_corner_is_proven_without_carving_unknown_future_space():
    g = free_grid(config()); pose = np.array([-.00099041, -.00325002, -.10760003])
    cell = tuple(g.cells([.325, .175])); g.seen[cell] = 0.
    ego_view(g, pose)
    assert not ArcChecker(g).batch_poses([pose], margin=0., require_known=True).all()
    before = g.seen.copy(), g.log_odds.copy()
    checker = StartupEgressChecker(g, [0., 0.])
    assert checker.batch_poses([pose]).all()
    assert leased_motion_safe(checker, pose, [0., 0.], [0., 0.])
    future = pose.copy(); future[0] += .02
    assert not checker.batch_poses([future]).all()  # A real unknown future corner is still blocked.
    assert np.array_equal(before[0], g.seen) and np.array_equal(before[1], g.log_odds)
    g.log_odds[cell] = 3.
    assert not StartupEgressChecker(g, [0., 0.]).batch_poses([pose]).all()


def test_ego_proof_expires_with_source_and_never_overrides_rgb_veto():
    g = free_grid(config()); pose = np.array([-.00099041, -.00325002, -.10760003])
    cell = tuple(g.cells([.325, .175])); g.seen[cell] = 0.; ego_view(g, pose)
    g.time += .1
    assert not StartupEgressChecker(g, [0., 0.]).batch_poses([pose]).all()
    g.time = g.ray_refinement.current.time
    g.config['rgb_height_guard']['enabled'] = True
    g.rgb_height_occupied[cell] = 1.
    assert not StartupEgressChecker(g, [0., 0.]).batch_poses([pose]).all()


def test_rotation_reserve_stops_while_the_original_full_brake_is_still_safe():
    c = config(); g = free_grid(c)
    pose = np.array([-.00286666, -.00622655, .215])
    g.seen[tuple(g.cells([.025, -.275]))] = 0.
    checker = StartupEgressChecker(g, [0., 0.])
    c['startup_active_observation']['joint_escape_search'] = False
    assert leased_motion_safe(checker, pose, [0., 0.], [0., .06])
    c['startup_active_observation']['joint_escape_search'] = True
    assert not leased_motion_safe(checker, pose, [0., 0.], [0., .06])
    assert checker.last_reason == 'startup_replanning_reserve_blocked'
    assert leased_motion_safe(checker, pose, [0., .06], [0., 0.])


def test_joint_search_finds_short_reverse_when_old_six_cm_minimum_is_blocked():
    c = config(); g = free_grid(c)
    g.log_odds[tuple(g.cells([.40, 0.]))] = 3.
    g.seen[tuple(g.cells([-.39, 0.]))] = 0.
    checker = StartupEgressChecker(g, [0., 0.]); pose = np.zeros(3)
    assert not checker.motion(pose, [-.06, 0.], 1.)
    o = StartupObservation(c); o.initial_rotation_safe = False; o.activate(pose, 0.)
    o.station_peeks = {1, -1}; o.pending_connection = True
    assert o.select(checker, pose, [0., 0.], .6)
    assert o.kind == 'translation' and o.sign == -1 and o.length <= .03
    candidates = o.decision['candidates']
    assert any(e['distance_m'] > 0 for e in candidates)
    assert any(e['distance_m'] < 0 for e in candidates)


def test_a_checked_translation_is_considered_before_partial_panorama_admission():
    c = config(); g = free_grid(c)
    g.seen[tuple(g.cells([-.35, 0.]))] = 0.
    pose = np.zeros(3); checker = StartupEgressChecker(g, [0., 0.])
    o = StartupObservation(c); o.initial_rotation_safe = False; o.activate(pose, 0.)
    o.station_peeks = {1, -1}; o.stage = 'observation_plan'
    command, reason = o.step(checker, pose, [0., 0.], .4, .4, True, .6)
    assert reason == 'startup_observation_forward' and command[0] > 0.
    assert not o.ready and o.translation_actions == 1


def test_already_safe_start_has_no_extra_recovery_actions(monkeypatch):
    from rgbnav.practical_navigator import PracticalNavigator
    from test_practical_motion import geometry
    c = config(); g = free_grid(c); n = PracticalNavigator(c)
    monkeypatch.setattr(n, 'refresh_geometry', lambda *args: None)
    target = SimpleNamespace(confirmed=lambda t: False, pursuit=lambda t: None, center=None)
    result = n.step(g, geometry(c, np.zeros(3), 0.), target, 0.)
    assert result['reason'] == 'initial_panorama'
    assert n.startup_survey.observation.action_id == 0


def recorded_escape_grid(name='startup049_escape'):
    from rgbnav.ray_refinement import RayRefinement, RayView
    g=free_grid(config());folder=Path(__file__).parent/'fixtures/recorded_maps'/name
    with np.load(folder/'map.npz') as data:
        for name in g.FIELDS:setattr(g,name,data[name].copy())
        g.origin=data['origin'].copy();g.time=float(data['time']);g.uncertainty_m=float(data['uncertainty'])
        pose=data['pose'].copy();views=[]
        for index in range(len(data['ray_time'])):
            view=RayView.__new__(RayView);view.valid=True
            for name in ['pose','rotation','origin','ranges','time','bound','step']:
                setattr(view,name,data['ray_'+name][index].copy())
            views.append(view)
    context=RayRefinement(g.config);context.current=views[0];context.history=views[1:]
    g.ray_refinement=context
    return g,pose


def test_recorded_049_map_has_a_bounded_route_to_a_sideways_full_rotation_site():
    from rgbnav.startup_route import StartupRoute,edge_twist
    from rgbnav.arc_planner import checked_arc_prefix
    g,pose=recorded_escape_grid();checker=StartupEgressChecker(g,[0.,0.]);route=StartupRoute(g.config)
    path=route.plan(checker,pose,.6,.2)
    assert path is not None,route.info
    assert checked_arc_prefix(checker,path)[1] is None
    assert checker.rotation_clear(path[-1,:2]) and path[-1,1]>.10
    twists=[edge_twist(a,b) for a,b in zip(path[:-1],path[1:])]
    assert sum(abs(d) for d,a in twists)<=.6+1e-9
    assert sum(max(0.,-d) for d,a in twists)<=.2+1e-9
    assert route.info['reverse_maneuvers']<=2
    assert any(d<0. for d,a in twists) and any(d>0. for d,a in twists)
    route.begin(path,0.)
    velocity=np.zeros(2);initial=pose.copy();backed=False
    for tick in range(300):
        command,why=route.command(checker,pose,velocity,tick/10,.6,.2)
        # This is a frozen map: once the feedback sweep needs another scan,
        # it must stop instead of inventing that physical observation.
        if why in ('route_tracking_replan','route_current_map_replan'):
            assert not command.any();break
        if command.any():assert leased_motion_safe(checker,pose,velocity,command)
        backed |= command[0]<0.
        if why=='route_complete':break
        for _ in range(3):
            velocity+=np.clip(command-velocity,[-.02,-.05],[.02,.05])
            from rgbnav.curvature_map import advance
            pose=advance(pose,velocity,1/30)
    assert tick<299 and backed
    assert np.linalg.norm(pose[:2]-initial[:2])>.02


def test_startup_signed_arc_follower_executes_direction_changes_in_observed_space():
    from rgbnav.startup_route import StartupRoute
    from rgbnav.curvature_map import advance
    g=free_grid(config());checker=StartupEgressChecker(g,[0.,0.]);route=StartupRoute(g.config)
    pose=np.zeros(3);path=[pose.copy()]
    for twist in ([-.06,.15],[0.,.60],[.12,0.],[0.,-.50],[-.06,-.15]):
        path.append(advance(path[-1],twist,1.))
    route.begin(path,0.);velocity=np.zeros(2);directions=set()
    for tick in range(250):
        command,why=route.command(checker,pose,velocity,tick/10,.6,.2)
        assert why not in ('route_tracking_replan','route_current_map_replan'),(tick,why,route.cursor,pose)
        if command[0]:directions.add(int(np.sign(command[0])))
        if why=='route_complete':break
        for _ in range(3):
            velocity+=np.clip(command-velocity,[-.02,-.05],[.02,.05]);pose=advance(pose,velocity,1/30)
    assert tick<249 and directions=={-1,1}
    assert np.linalg.norm(pose[:2]-path[-1][:2])<.025


def test_retained_source_branch_only_brakes_with_small_c1_change_and_current_obstacle_clearance():
    from rgbnav.startup_brake import StartupBrake
    from rgbnav.curvature_map import advance
    c=config();g=free_grid(c);brake=StartupBrake(c);pose=np.zeros(3)
    checker=StartupEgressChecker(g,[0.,0.]);assert leased_motion_safe(checker,pose,[0.,0.],[0.,.3])
    brake.remember(pose,[0.,0.],[0.,.3],0.)
    velocity=np.zeros(2)
    for _ in range(3):
        velocity+=np.clip([0.,.3]-velocity,[-.02,-.05],[.02,.05]);pose=advance(pose,velocity,1/30)
    pose[:2]+=[.001,-.002]
    assert brake.allows(g,pose,velocity,.1,.1,True)
    assert brake.info['zero_command_only'] and brake.count==1
    assert not brake.allows(g,pose+[.02,0.,0.],velocity,.1,.1,True)
    assert not brake.allows(g,pose,velocity,.1,.1,False)
    assert not brake.allows(g,pose,velocity,.9,.9,True)
    g.log_odds[tuple(g.cells([0.,0.]))]=3.
    assert not brake.allows(g,pose,velocity,.1,.1,True)
    fresh=StartupBrake(c);fresh.remember(np.zeros(3),[0.,0.],[0.,.3],0.)
    assert not fresh.allows(g,pose,velocity,.3,.3,True)


def test_route_turn_localization_jitter_does_not_spend_translation_budget(monkeypatch):
    from rgbnav.practical_navigator import PracticalNavigator
    from test_practical_motion import geometry
    c=config();g=free_grid(c);n=PracticalNavigator(c);survey=n.startup_survey;o=survey.observation
    monkeypatch.setattr(n,'refresh_geometry',lambda *args:None)
    survey.egress_anchor=np.zeros(2);o.initial_rotation_safe=False;o.activate(np.zeros(3),0.)
    o.route.begin([[0.,0.,0.],[0.,0.,1.]],0.);o.stage=survey.stage='observation_route';o.kind='route'
    target=SimpleNamespace(confirmed=lambda t:False,pursuit=lambda t:None,center=None)
    for tick in range(15):
        pose=np.array([(-1.)**tick*.002,0.,tick*.03])
        result=n.step(g,geometry(c,pose,tick/10),target,tick/10)
        assert result['failure'] is None
        assert result['command_vw'][0]==0.
    assert survey.egress_distance==0.


def test_recorded_049_tracking_uses_a_safe_straight_prefix_when_icp_feedback_is_blocked():
    from rgbnav.startup_route import StartupRoute
    g,pose=recorded_escape_grid('startup049_tracking');checker=StartupEgressChecker(g,[0.,0.])
    file=Path(__file__).parent/'fixtures/recorded_maps/startup049_tracking/map.npz'
    with np.load(file) as data:path=data['path_se2'].copy()
    route=StartupRoute(g.config);route.begin(path,5.5)
    before=g.seen.copy(),g.log_odds.copy()
    command,why=route.command(checker,pose,[0.,0.],5.6,.5,.17)
    assert why=='route_follow' and command[0]>0. and command[1]==0.
    assert leased_motion_safe(checker,pose,[0.,0.],command)
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)
    g.live_guard_at[tuple(g.cells(pose[:2]))]=g.time
    command,why=route.command(StartupEgressChecker(g,[0.,0.]),pose,[0.,0.],5.7,.5,.17)
    assert not command.any() and why=='route_current_map_replan'


def test_an_empty_route_offer_does_not_spend_a_translation_action(monkeypatch):
    g=free_grid(config());checker=StartupEgressChecker(g,[0.,0.]);o=StartupObservation(g.config)
    o.initial_rotation_safe=False;o.activate(np.zeros(3),0.);o.turn_actions=2;o.station_peeks={1,-1}
    o.stage='observation_plan'
    monkeypatch.setattr(checker,'rotation_clear',lambda xy:False)
    monkeypatch.setattr(o.route,'plan',lambda *args:np.array([[0.,0.,0.],[.05,0.,0.]]))
    command,why=o.step(checker,np.zeros(3),[0.,0.],.4,.4,True,.6)
    assert why=='startup_escape_route_ready' and o.translation_actions==0
    g.log_odds[tuple(g.cells([0.,0.]))]=3.
    command,why=o.step(StartupEgressChecker(g,[0.,0.]),np.zeros(3),[0.,0.],.5,.5,True,.6)
    assert not command.any() and o.translation_actions==0


def test_stopped_scan_can_continue_a_reverse_maneuver_without_new_sign_change(monkeypatch):
    from rgbnav.startup_route import StartupRoute,edge_twist
    g=free_grid(config());route=StartupRoute(g.config);checker=StartupEgressChecker(g,[0.,0.])
    monkeypatch.setattr(checker,'rotation_clear',lambda xy:xy[0]<-.015)
    path=route.plan(checker,np.zeros(3),.1,.1,reverse_actions_left=0,initial_direction=-1)
    assert path is not None and route.info['reverse_maneuvers']==0
    assert all(edge_twist(a,b)[0]<=0. for a,b in zip(path[:-1],path[1:]))


def test_command_odometry_integrates_native_ramp_once_and_includes_expiry_braking():
    from rgbnav.practical_navigator import PracticalNavigator
    n=PracticalNavigator(config());n.update_actuator_velocity(0.)
    n.last_command=np.array([-.06,0.]);n.command_issued_at=0.
    n.update_actuator_velocity(.1)
    assert n.commanded_reverse_m==pytest.approx(.004)
    n.update_actuator_velocity(.1)
    assert n.commanded_reverse_m==pytest.approx(.004)
    n.update_actuator_velocity(.2)
    assert n.commanded_reverse_m==pytest.approx(.010)
    n.update_actuator_velocity(.3)
    assert n.commanded_reverse_m==pytest.approx(.012)
    assert n.commanded_distance_m==pytest.approx(.012)
    assert np.max(abs(n.safety_velocity))<1e-8


def test_recorded_049_stops_at_an_already_certified_site_before_chasing_the_final_waypoint():
    g,pose=recorded_escape_grid('startup049_reached');checker=StartupEgressChecker(g,[0.,0.])
    file=Path(__file__).parent/'fixtures/recorded_maps/startup049_reached/map.npz'
    with np.load(file) as data:path=data['path_se2'].copy();previous=data['previous'].copy()
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(pose,g.time)
    o.route.begin(path,g.time-10.);o.stage='observation_route';o.kind='route'
    assert np.linalg.norm(path[-1,:2]-pose[:2])>.03
    stop=o.sequence(pose,previous,[0.,0.])[0]
    assert checker.rotation_clear(stop[:2])
    before=g.seen.copy(),g.log_odds.copy()
    command,why=o.step(checker,pose,previous,g.time,g.time,True,.3)
    assert not command.any() and why=='startup_escape_rotation_site_stop'
    assert o.stage=='observation_hold' and not o.ready
    assert o.route.info['execution_status']=='full_rotation_site_reached_early'
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_recorded_127_reopens_native_checked_peeks_after_a_translation():
    g,pose=recorded_escape_grid('startup127_reobserve');g.config['startup_active_observation']['targeted_observation']=False;checker=StartupEgressChecker(g,[0.,0.])
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(pose,g.time)
    o.turn_actions=2;o.translation_actions=1;o.reverse_actions=1;o.reverse_distance=.022
    before=g.seen.copy(),g.log_odds.copy()
    assert o.select(checker,pose,np.zeros(2),.578)
    assert o.kind=='turn' and o.decision['chosen']['side'] is not None
    command=o.choose_command(checker,pose,np.zeros(2),.578)
    assert command is not None and command[0]==0. and command[1]!=0.
    assert leased_motion_safe(checker,pose,np.zeros(2),command)
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_recorded_127_permits_a_safe_information_gain_with_temporary_score_loss():
    g,pose=recorded_escape_grid('startup127_reobserve');g.config['startup_active_observation']['targeted_observation']=False;checker=StartupEgressChecker(g,[0.,0.])
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(pose,g.time)
    o.turn_actions=2;o.translation_actions=1;o.reverse_actions=1;o.reverse_distance=.022
    o.station_peeks={1,-1};o.history=[np.zeros(3),pose.copy()]
    before=g.seen.copy(),g.log_odds.copy()
    assert o.select(checker,pose,np.zeros(2),.578)
    assert o.decision['chosen']['exploration'] and o.exploration_actions==1
    assert any(c.get('bounded_exploration_candidate') and c['improvement']<0.
               for c in o.decision['candidates'])
    o.exploration_actions=2;o.force_translation=False;o.pending_connection=False
    assert not o.select(checker,pose,np.zeros(2),.578)
    g.log_odds[tuple(g.cells(pose[:2]))]=3.
    o.exploration_actions=0
    assert not o.select(StartupEgressChecker(g,[0.,0.]),pose,np.zeros(2),.578)
    assert np.array_equal(before[0],g.seen)
    assert not np.array_equal(before[1],g.log_odds)  # Only the test's explicit obstacle changed.


def test_route_turn_requests_braking_as_soon_as_yaw_is_within_tolerance():
    from rgbnav.startup_route import StartupRoute
    g=free_grid(config());checker=StartupEgressChecker(g,[0.,0.]);route=StartupRoute(g.config)
    route.begin([[0.,0.,0.],[0.,0.,.18],[.05*np.cos(.18),.05*np.sin(.18),.18]],0.)
    command,why=route.command(checker,np.array([0.,0.,.16]),np.array([0.,.08]),.6,.6,.2)
    assert not command.any() and why=='brake_for_route_turn_end' and route.cursor==0
    command,why=route.command(checker,np.array([0.,0.,.165]),np.zeros(2),.7,.6,.2)
    assert command[0]>0. and route.cursor==1 and why=='route_follow'


def test_route_planning_receives_only_time_left_after_full_panorama_reserve(monkeypatch):
    g=free_grid(config());checker=StartupEgressChecker(g,[0.,0.]);o=StartupObservation(g.config)
    o.initial_rotation_safe=False;o.activate(np.zeros(3),0.);o.stage='observation_plan'
    o.turn_actions=2;o.station_peeks={1,-1};budgets=[]
    monkeypatch.setattr(checker,'rotation_clear',lambda xy:False)
    def plan(*args):
        budgets.append(args[-1]);return np.array([[0.,0.,0.],[.05,0.,0.]])
    monkeypatch.setattr(o.route,'plan',plan)
    _,why=o.step(checker,np.zeros(3),np.zeros(2),5.,5.,True,.6,25.)
    assert why=='startup_escape_route_ready' and budgets==[14.5]


@pytest.mark.parametrize('key,value',[('panorama_reserve_s',0.),('panorama_reserve_s',float('nan')),
                                    ('time_aware_route',1),('bounded_exploration','yes'),('precise_short_moves',1),
                                    ('resume_interrupted_moves',1),('require_fine_goal_arrival',1)])
def test_time_and_exploration_options_cannot_disable_declared_bounds(tmp_path,key,value):
    import json
    c=config();c['startup_active_observation'][key]=value
    file=tmp_path/'invalid.json';file.write_text(json.dumps(c))
    with pytest.raises(ValueError):load_config(file)


def test_recorded_112_reobserves_instead_of_committing_a_route_that_consumes_panorama_time():
    from rgbnav.startup_route import StartupRoute
    g,pose=recorded_escape_grid('startup112_timing');checker=StartupEgressChecker(g,[0.,0.])
    g.config['startup_active_observation']['fine_route_fallback']=False
    route=StartupRoute(g.config);before=g.seen.copy(),g.log_odds.copy()
    assert route.plan(checker,pose,.6,.2,time_left=14.5) is None
    assert route.info['reason']=='route_time_would_consume_panorama_reserve'
    assert route.info['estimated_execution_s']>14.5
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(pose,g.time)
    o.turn_actions=3;o.station_peeks={1,-1};o.history=[np.zeros(3)]
    assert o.select(checker,pose,np.zeros(2),.6)
    assert o.kind=='translation' and o.sign>0. and o.length<=.05
    command=o.choose_command(checker,pose,np.zeros(2),.6)
    assert command is not None and leased_motion_safe(checker,pose,np.zeros(2),command)
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_recorded_112_early_site_needs_reserve_but_049_can_still_stop_early():
    for name,expected in [('startup112_early_site',False),('startup049_reached',True)]:
        g,pose=recorded_escape_grid(name);checker=StartupEgressChecker(g,[0.,0.])
        with np.load(Path(__file__).parent/'fixtures/recorded_maps'/name/'map.npz') as data:
            previous=data['previous'].copy();path=data['path_se2'].copy()
        o=StartupObservation(g.config);o.route.begin(path,g.time-5.)
        stop=o.sequence(pose,previous,[0.,0.])[0]
        assert checker.rotation_clear(stop[:2])
        before=g.seen.copy(),g.log_odds.copy();margin=checker.margin
        assert o.early_site_has_reserve(checker,stop)==expected
        assert checker.margin==margin
        assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_recorded_112_fully_known_survey_can_use_checked_slow_prefix_without_relocating():
    from rgbnav.practical_navigator import PracticalNavigator
    g,pose=recorded_escape_grid('startup112_panorama');checker=StartupEgressChecker(g,[0.,0.])
    n=PracticalNavigator(g.config);survey=n.startup_survey
    n._grid=g;n._pose=pose;n.time_s=g.time;n.startup_scan_time=g.time;n.precision_quality_good=True
    n.actuator_velocity=np.array([0.,.2]);n.actuator_time=g.time
    n.last_command=np.array([0.,.2]);n.command_issued_at=g.time-.1
    n.scan_start=0.;n._survey_last_yaw=pose[2]
    n._survey_net_angle=4.8;n._survey_coverage_progress_time=g.time;n.covered[:9]=True
    n._survey_coverage_count=9;survey.egress_anchor=np.zeros(2);survey.stage='survey'
    survey.observation.initial_rotation_safe=False;survey.observation.ready_kind='fully_known_circle'
    target=SimpleNamespace(confirmed=lambda t:False,pursuit=lambda t:None,center=None)
    for speed in (.7,.4,.2):assert not leased_motion_safe(checker,pose,n.safety_velocity,[0.,speed])
    result=survey.step(n,g,pose,target,g.time)
    assert result['reason']=='initial_panorama' and result['failure'] is None
    assert result['command_vw']==[0.,.1] and survey.stage=='survey'
    assert leased_motion_safe(checker,pose,n.safety_velocity,result['command_vw'])


def test_recorded_127_peek_ranks_reachable_new_views_instead_of_returning_to_seen_yaw():
    from rgbnav.curvature_map import advance
    g,pose=recorded_escape_grid('startup127_progressive');g.config['startup_active_observation']['targeted_observation']=False;checker=StartupEgressChecker(g,[0.,0.])
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(pose,g.time)
    o.turn_actions=4;o.translation_actions=2;o.reverse_actions=1;o.reverse_distance=.022
    o.route_last_sign=-1.
    o.observed_views=[advance(pose,[0.,-.18],1.),pose.copy()]
    before=g.seen.copy(),g.log_odds.copy()
    assert o.select(checker,pose,np.zeros(2),.5)
    assert o.kind=='turn' and o.sign>0.
    selected=o.decision['chosen'];assert selected['side'] is not None
    assert any(c.get('rejection')=='nearby_heading_already_observed' for c in o.decision['candidates'])
    assert any(abs(c.get('checked_view_angle_rad',0.))<abs(c.get('angle_rad',0.))-1e-4
               for c in o.decision['candidates'] if c['kind']=='peek' and c.get('safe_prefix'))
    command=o.choose_command(checker,pose,np.zeros(2),.5)
    assert command is not None and leased_motion_safe(checker,pose,np.zeros(2),command)
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def test_recorded_127_exploration_can_trade_visibility_for_real_obstacle_distance():
    g,pose=recorded_escape_grid('startup127_reobserve');g.config['startup_active_observation']['targeted_observation']=False;checker=StartupEgressChecker(g,[0.,0.])
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(pose,g.time)
    o.turn_actions=2;o.translation_actions=1;o.reverse_actions=1;o.reverse_distance=.022
    o.route_last_sign=-1.;o.station_peeks={1,-1};o.history=[np.zeros(3),pose.copy()]
    assert o.select(checker,pose,np.zeros(2),.578)
    chosen=o.decision['chosen'];assert chosen['exploration'] and chosen['proposed_distance_m']<0.
    candidate=next(c for c in o.decision['candidates'] if c.get('distance_m')==chosen['proposed_distance_m']
                   and c.get('approach_turn_rad')==chosen['approach_turn_rad'])
    assert candidate['safe'] and candidate['improvement']<0.
    assert candidate['geometric_obstacle_distance_m']>o.decision['current_site']['geometric_obstacle_distance_m']+.015
    assert candidate['predicted_unknown_visible_m2']<o.decision['current_site']['predicted_unknown_visible_m2']


def test_local_stopped_reverse_continuation_does_not_spend_another_maneuver():
    c=config();g=free_grid(c);g.log_odds[tuple(g.cells([.40,0.]))]=3.
    checker=StartupEgressChecker(g,[0.,0.]);o=StartupObservation(c)
    o.initial_rotation_safe=False;o.activate(np.zeros(3),0.);o.station_peeks={1,-1}
    o.route_last_sign=-1.;o.reverse_actions=2;o.reverse_distance=.04
    assert o.select(checker,np.zeros(3),np.zeros(2),.5)
    assert o.sign<0. and o.reverse_actions==2
    o.route_last_sign=1.;o.force_translation=False
    o.select(checker,np.zeros(3),np.zeros(2),.5)
    assert all(c.get('rejection')=='motion_budget' for c in o.decision['candidates']
               if c.get('distance_m',0.)<0.)
    o.route_last_sign=-1.;o.reverse_distance=.195
    o.select(checker,np.zeros(3),np.zeros(2),.5)
    assert all(c.get('rejection')=='motion_budget' for c in o.decision['candidates']
               if c.get('distance_m',0.)<0.)


@pytest.mark.parametrize('sign',[1.,-1.])
def test_short_translation_reaches_the_scored_endpoint_without_exceeding_it(sign):
    from rgbnav.curvature_map import advance
    g=free_grid(config());checker=StartupEgressChecker(g,[0.,0.]);o=StartupObservation(g.config)
    pose=np.zeros(3);velocity=np.zeros(2);o.initial_rotation_safe=False;o.activate(pose,0.)
    o.stage='observation_move';o.kind='translation';o.sign=sign;o.length=.025
    o.start=pose.copy();o.started=0.;commands=[]
    for tick in range(40):
        command,why=o.step(checker,pose,velocity,tick/10,tick/10,True,.6)
        if command.any():
            commands.append(command.copy());assert leased_motion_safe(checker,pose,velocity,command)
        for _ in range(3):
            velocity+=np.clip(command-velocity,[-.02,-.05],[.02,.05]);pose=advance(pose,velocity,1/30)
        if o.stage=='observation_hold' and np.max(abs(velocity))<1e-9:break
    assert tick<39 and .90*o.length<=sign*pose[0]<=o.length+1e-9
    assert any(abs(c[0])==.01 for c in commands)


def test_recorded_112_fine_fallback_finds_a_short_certified_connection_missed_by_coarse_search():
    from rgbnav.startup_route import StartupRoute
    from rgbnav.arc_planner import checked_arc_prefix
    g,pose=recorded_escape_grid('startup112_fine_connection');checker=StartupEgressChecker(g,[0.,0.])
    before=g.seen.copy(),g.log_odds.copy();route=StartupRoute(g.config)
    path=route.plan(checker,pose,.5067096472246969,.2,time_left=9.4)
    assert path is not None,route.info
    assert route.info['fine_fallback_attempted'] and route.info['search_resolution_m']==.015
    assert route.info['estimated_execution_s']<=9.4 and route.info['path_length_m']<=.25
    assert route.info['reverse_length_m']<=.2 and route.info['reverse_maneuvers']<=2
    assert checked_arc_prefix(checker,path)[1] is None and checker.rotation_clear(path[-1,:2])
    route.begin(path,g.time)
    command,why=route.command(checker,pose,np.zeros(2),g.time,.5067096472246969,.2)
    assert command.any() and why=='route_follow'
    assert leased_motion_safe(checker,pose,np.zeros(2),command)
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


def interrupted_recorded_move():
    g,pose=recorded_escape_grid('startup127_interrupted_move');o=StartupObservation(g.config)
    o.initial_rotation_safe=False;o.activate(pose,g.time)
    with np.load(Path(__file__).parent/'fixtures/recorded_maps/startup127_interrupted_move/map.npz') as data:
        o.start=data['action_start_pose'].copy();o.started=float(data['action_started_time'])
        o.length=float(data['action_length_m'])
    o.kind='translation';o.sign=-1.;o.stage='observation_hold';o.resume_translation=True
    o.observe_since=9.3;o.scan_count=3;o.last_scan=9.6
    o.translation_actions=2;o.reverse_actions=1;o.route_last_sign=-1.;o.reverse_distance=.03433333333333329
    return g,pose,o,StartupEgressChecker(g,[0.,0.])


def test_recorded_127_finishes_the_original_remaining_retreat_after_stopped_scans():
    g,pose,o,checker=interrupted_recorded_move();before=g.seen.copy(),g.log_odds.copy()
    assert not checker.motion(pose,[-.02,0.],1.)
    original_start=o.start.copy();deadline=o.started+o.settings['action_timeout_s']
    command,why=o.step(checker,pose,np.zeros(2),g.time,g.time,True,.5)
    assert command[0]==-.01 and why=='startup_observation_reverse'
    assert leased_motion_safe(checker,pose,np.zeros(2),command)
    assert o.stage=='observation_move' and o.interrupted_move_resumes==1
    assert o.translation_actions==2 and o.reverse_actions==1
    assert o.started+o.settings['action_timeout_s']==deadline and np.array_equal(o.start,original_start)
    assert np.array_equal(before[0],g.seen) and np.array_equal(before[1],g.log_odds)


@pytest.mark.parametrize('condition',['deadline','unsettled','scan_invalid','remaining_blocked','rescan_budget'])
def test_interrupted_move_waits_or_replans_when_its_original_resume_contract_fails(condition):
    g,pose,o,checker=interrupted_recorded_move()
    previous=np.zeros(2);scan_valid=True
    if condition=='deadline':o.started=g.time-o.settings['action_timeout_s']
    if condition=='unsettled':previous[0]=-.02
    if condition=='scan_invalid':scan_valid=False
    if condition=='remaining_blocked':o.length=.1
    if condition=='rescan_budget':o.move_rescans=2
    command,why=o.step(checker,pose,previous,g.time,g.time,scan_valid,.5)
    assert not command.any() and o.interrupted_move_resumes==0
    assert o.translation_actions==2 and o.reverse_actions==1


def test_recorded_112_fine_route_continues_towards_its_goal_instead_of_stopping_95mm_early():
    g,pose=recorded_escape_grid('startup112_fine_early_stop');checker=StartupEgressChecker(g,[0.,0.])
    with np.load(Path(__file__).parent/'fixtures/recorded_maps/startup112_fine_early_stop/map.npz') as data:
        path=data['path_se2'].copy();previous=data['previous'].copy()
    o=StartupObservation(g.config);o.initial_rotation_safe=False;o.activate(pose,g.time)
    o.route.begin(path,g.time-3.5);o.route.cursor=3;o.route.info['fine_fallback_attempted']=True
    o.stage='observation_route';o.kind='route';o.route_counted=True;o.reverse_actions=1;o.route_last_sign=-1.
    stop=o.sequence(pose,previous,[0.,0.])[0]
    assert checker.rotation_clear(stop[:2]) and np.linalg.norm(stop[:2]-path[-1,:2])>.09
    command,why=o.step(checker,pose,previous,g.time,g.time,True,.35)
    assert command.any() and why=='startup_escape_route'
    assert leased_motion_safe(checker,pose,previous,command)

