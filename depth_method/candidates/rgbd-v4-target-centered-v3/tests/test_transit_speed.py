"""End-to-end speed admission, live braking and bounded checkpoint behavior."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import pytest
from femto_dev.stage2_motion_limits import stage2_linear_limit
from femto_dev.stage2_nav3d import load_nav3d, Nav3DReceiver
from femto_dev import stage2_nav3d
from femto_dev.stage2_execution import ControlMailbox
from rgbd_v2.configuration import apply_runtime_contract
from rgbd_v2.continuous_transit import ContinuousTransit
from rgbd_v2.full_height_map import FullHeightMap, FullHeightChecker
from rgbd_v2.planner_adapter import RoutePlannerAdapter
from rgbd_v2.policy import DepthV2Policy
from rgbdnav.planning import advance


PROFILE = Path(stage2_nav3d.__file__).resolve().parents[1]/'config/femto_depth_v2_transit_speed_v4.json'


def world():
    config = load_nav3d(PROFILE)
    config['mapping']['extent_m'] = 8.
    config['development']['stage2_navigation']['search']['soft_wall_budget_s'] = 2.
    grid = FullHeightMap(config); grid.time = 1.; grid.free_at[:] = grid.time
    nav = config['development']['stage2_navigation']
    checker = FullHeightChecker(grid, nav['depth_v2'])
    policy = DepthV2Policy.__new__(DepthV2Policy)
    policy.settings = nav; policy.config = config; policy.stage = 2
    policy.grid = grid; policy.checker = checker; policy.current_applied = np.zeros(2)
    policy.blocker = None
    return config, grid, checker, policy


def packet(config, speed=.15, stage=2, stamp=1., sequence=1):
    revision = config['development']['stage2_navigation']['revision']
    return dict(method_revision=revision, policy_revision=revision, epoch='speed-test',
        stage=stage, command_vw=[speed, 0.], lidar_used=False, oracle_used=False,
        observation_time_s=stamp, valid_for_s=.2, observation_sequence=sequence,
        observation_wall_monotonic_s=stamp, decision_wall_monotonic_s=stamp,
        clock_id='local_monotonic', geometry_epoch=0, map_revision=1,
        all_early_brakes_certified=True)


@pytest.mark.parametrize('value', [0., -.1, .15001, float('nan'), float('inf'), True])
def test_out_of_contract_or_nonfinite_speed_is_rejected(value):
    with pytest.raises(ValueError):
        stage2_linear_limit({'stage2_linear_speed_limit_m_s': value})


def test_actuator_ceiling_cannot_be_bypassed_by_profile():
    with pytest.raises(ValueError):
        stage2_linear_limit({'stage2_linear_speed_limit_m_s': .15}, {'linear_speed_m_s': .12})


def test_cruise_above_shared_limit_cannot_load():
    config = load_nav3d(PROFILE)
    config['development']['stage2_navigation']['stage2_linear_speed_limit_m_s'] = .12
    with pytest.raises(ValueError): apply_runtime_contract(config)


def test_legacy_profile_keeps_old_speed_in_controller_checker_and_receiver():
    config, grid, checker, policy = world()
    del policy.settings['stage2_linear_speed_limit_m_s']
    settings = deepcopy(policy.settings['depth_v2']['continuous_transit'])
    settings.pop('cruise_speed_m_s')
    transit = ContinuousTransit(settings)
    assert stage2_linear_limit(policy.settings) == .12
    assert not policy._gate(np.zeros(3), np.array([.15, 0.]))
    assert not checker.certify_native_lease(np.zeros(3), [0., 0.], [.15, 0.])
    assert not Nav3DReceiver(config, 'speed-test').offer(packet(config), 1.)
    assert transit.settings.get('cruise_speed_m_s', .12) == .12


def test_peak_speed_survives_real_gates_and_receiver_ramp_with_original_expiry():
    config, _, checker, policy = world()
    assert policy._gate(np.zeros(3), np.array([.15, 0.]))
    assert policy._lease_safe(np.zeros(3), np.zeros(2), np.array([.15, 0.]))
    receiver = Nav3DReceiver(config, 'speed-test')
    first = packet(config)
    assert receiver.offer(first, 1.)
    assert not receiver.offer(first, 1.)
    applied = np.zeros(2); values = []
    for i in range(15):
        stamp = 1.+i/30
        if i in (3, 6):
            assert receiver.offer(packet(config, stamp=stamp, sequence=i+1), stamp)
        previous = applied.copy()
        applied = receiver.tick(stamp, applied[0], applied[1]); values.append(applied.copy())
        assert np.max(abs(applied-previous)) <= .02000001
    assert max(x[0] for x in values) == pytest.approx(.15)
    assert not receiver.lease.command(1.5).any()
    assert checker.certify_native_lease(np.zeros(3), [.15, 0.], [.15, 0.])


@pytest.mark.parametrize('stage,speed', [(2,.151), (2,-.01), (3,.031), (1,.01)])
def test_receiver_does_not_leak_stage_two_speed_to_other_stages(stage, speed):
    config, _, _, _ = world()
    assert not Nav3DReceiver(config, 'speed-test').offer(packet(config, speed, stage), 1.)


def test_wall_clock_mailbox_shares_speed_and_retains_expiry_and_stage_three_limit():
    config, _, _, _ = world(); now = [1.]
    mailbox = ControlMailbox('speed-test', .2, clock=lambda: now[0], stage2_linear_limit=.15)
    mailbox.update_world_version(0, 1)
    assert mailbox.offer(packet(config))
    assert mailbox.command()[0] == .15
    assert not mailbox.offer(packet(config, .04, 3, sequence=2))
    now[0] = 1.21
    assert not mailbox.command().any()


def test_fast_braking_cannot_inherit_the_shorter_slow_speed_clearance():
    _, grid, checker, _ = world()
    ij = grid.cells([.36, 0.]); grid.occupied[ij[0], ij[1], 0] = True
    grid.hit_z[tuple(ij)] = .18; grid.revision += 1
    assert checker.assess(np.zeros(3))['valid']
    assert checker.certify_native_lease(np.zeros(3), [.04, 0.], [.04, 0.])
    assert not checker.certify_native_lease(np.zeros(3), [.15, 0.], [.15, 0.])


@pytest.mark.parametrize('change', ['obstacle', 'expired_free'])
def test_live_change_stops_the_longer_committed_checkpoint(change):
    config, grid, _, policy = world()
    nav = config['development']['stage2_navigation']; pose = np.zeros(3); goal = np.array([1.5,0.,0.])
    route = RoutePlannerAdapter(config).route(policy.checker, pose, goal, False)
    transit = ContinuousTransit(nav['depth_v2']['continuous_transit'])
    assert transit.begin(route, pose, goal, 'target_approach', goal, 1., 10, grid.geometry_epoch)
    assert transit.command(pose, 1., 10, True, lambda c: policy._gate(pose,c))[0] == .15
    if change == 'obstacle':
        ij=grid.cells([.15,0.]);grid.occupied[ij[0],ij[1],0]=True
    else: grid.time=122.
    grid.revision += 1
    assert not transit.command(pose, 1.1, 11, False, lambda c: policy._gate(pose,c)).any()
    assert transit.active is None


def test_new_checkpoint_is_longer_but_stays_inside_measured_prefix():
    config, grid, _, policy = world(); pose=np.zeros(3); goal=np.array([1.5,0.,0.])
    route=RoutePlannerAdapter(config).route(policy.checker,pose,goal,False)
    settings=config['development']['stage2_navigation']['depth_v2']['continuous_transit']
    transit=ContinuousTransit(settings)
    assert transit.begin(route,pose,goal,'target_approach',goal,1.,10,grid.geometry_epoch)
    assert transit.active['length']==pytest.approx(.9)
    transit.reset('short_measured_prefix')
    prefix=dict(route,reason='certified_task_pose_prefix_before_blocker',complete=False,
        path=[[0.,0.,0.],[.25,0.,0.]],commands=[[.15,0.]],durations_s=[.25/.15])
    assert transit.begin(prefix,pose,goal,'target_approach',goal,1.,10,grid.geometry_epoch)
    assert transit.active['length']==pytest.approx(.25)
    assert not transit.command(np.array([.25,0.,0.]),2.,20,False,
        lambda c:pytest.fail('A prefix endpoint requires stopping')).any()


def test_faster_transit_reaches_and_observes_its_checkpoint_without_micro_stops():
    config, grid, _, policy=world();pose=np.zeros(3);goal=np.array([1.5,0.,0.])
    route=RoutePlannerAdapter(config).route(policy.checker,pose,goal,False)
    transit=ContinuousTransit(policy.settings['depth_v2']['continuous_transit'])
    assert transit.begin(route,pose,goal,'target_approach',goal,1.,10,grid.geometry_epoch)
    checkpoint=transit.active['checkpoint'].copy();commands=[]
    for i in range(150):
        stamp=1.+i*.1;grid.time=stamp;grid.free_at[:]=stamp;grid.revision+=1
        command=transit.command(pose,stamp,10+i,not policy.current_applied.any(),lambda c:policy._gate(pose,c))
        if command is None: break
        commands.append(command.copy());pose=advance(pose,command,.1);policy.current_applied=command
    else: pytest.fail('Failed to reach and observe checkpoint')
    forward=np.flatnonzero(np.asarray(commands)[:,0]>0)
    assert np.all(np.diff(forward)==1)
    assert max(c[0] for c in commands)==pytest.approx(.15)
    assert np.linalg.norm(pose[:2]-checkpoint[:2])<=.04
    assert transit.last['status']=='checkpoint_observed'


def test_unknown_target_preserves_baseline_checkpoint_speed_and_lookahead():
    config,grid,_,policy=world();pose=np.zeros(3);goal=np.array([1.5,0.,0.])
    route=RoutePlannerAdapter(config).route(policy.checker,pose,goal,False)
    transit=ContinuousTransit(policy.settings['depth_v2']['continuous_transit'])
    assert transit.begin(route,pose,goal,'exploration',None,1.,10,grid.geometry_epoch)
    command=transit.command(pose,1.,10,True,lambda c:policy._gate(pose,c))
    assert command[0]==.12 and transit.active['length']==pytest.approx(.6)
    assert transit.last['tracking_lookahead_m']==.3
    assert transit.last['speed_policy']=='unlocalized_target_baseline'


def test_semantic_support_without_metric_target_cannot_enable_fast_transit():
    config,grid,_,policy=world();pose=np.zeros(3);goal=np.array([1.5,0.,0.])
    route=RoutePlannerAdapter(config).route(policy.checker,pose,goal,False)
    transit=ContinuousTransit(policy.settings['depth_v2']['continuous_transit'])
    assert transit.begin(route,pose,goal,'semantic_support_approach',None,1.,10,grid.geometry_epoch)
    assert transit.command(pose,1.,10,True,lambda c:policy._gate(pose,c))[0]==.12


def test_measured_target_acquisition_replans_before_using_the_fast_policy():
    config,grid,_,policy=world();pose=np.zeros(3);goal=np.array([1.5,0.,0.])
    route=RoutePlannerAdapter(config).route(policy.checker,pose,goal,False)
    transit=ContinuousTransit(policy.settings['depth_v2']['continuous_transit'])
    assert transit.begin(route,pose,goal,'exploration',None,1.,10,grid.geometry_epoch)
    assert not transit.context_valid(1.1,grid.geometry_epoch,goal)
    assert transit.active is None
    assert transit.begin(route,pose,goal,'target_staging_approach',goal,1.1,11,grid.geometry_epoch)
    assert transit.command(pose,1.1,11,True,lambda c:policy._gate(pose,c))[0]==.15


def test_endpoint_heading_does_not_chase_the_last_centimeters_with_a_sharp_turn():
    config,grid,_,policy=world();goal=np.array([1.5,0.,0.]);origin=np.zeros(3)
    route=RoutePlannerAdapter(config).route(policy.checker,origin,goal,False)
    transit=ContinuousTransit(policy.settings['depth_v2']['continuous_transit'])
    assert transit.begin(route,origin,goal,'target_staging_approach',goal,1.,10,grid.geometry_epoch)
    # Same geometry as the failed recorded controller near its 0.9m endpoint:
    # a truncated aim would produce a large turn despite a small cross error.
    pose=np.array([.832,.028,-.15]);commands=[]
    for i in range(80):
        stamp=1.+i*.1;grid.time=stamp;grid.free_at[:]=stamp;grid.revision+=1
        command=transit.command(pose,stamp,10+i,not policy.current_applied.any(),lambda c:policy._gate(pose,c))
        if command is None:break
        commands.append(command);pose=advance(pose,command,.1);policy.current_applied=command
    else:pytest.fail('Endpoint was not reached and observed')
    assert commands[0][0]>0 and abs(commands[0][1])<.1
    assert max(abs(c[1]) for c in commands)<.12
    assert np.linalg.norm(pose[:2]-np.array([.9,0.]))<=.04
    assert transit.last['status']=='checkpoint_observed'
