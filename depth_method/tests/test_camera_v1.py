from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import cv2
import numpy as np
import pytest
from rgbdnav.contracts import (RGBDFrame, base_from_optical, camera_visibility,
    depth_from_mm, load_config, pose_matrix, project_depth, transform)
from rgbdnav.odometry import RGBDOdometry, Tracking
from rgbdnav.planning import SE2Planner, advance
from rgbdnav.policy import DepthPolicy, ViewCoverage
from rgbdnav.receiver import CameraReceiver
from rgbdnav.targets import vertical_plane, TargetTracker
from rgbdnav.visibility_map import VisibilityMap, DepthSweep
from rgbnav.motion_lease import leased_motion_safe


@pytest.fixture
def config():
    return load_config()


def frame(config, depth=2., time_s=0., sequence=0):
    h, w = config['camera']['height'], config['camera']['width']
    return RGBDFrame(np.zeros((h, w, 3), np.uint8), np.full((h, w), depth, np.float32),
                     time_s, time_s, time_s, sequence)


def small_grid(config):
    c = deepcopy(config); c['mapping']['extent_m'] = 4.
    return VisibilityMap(c)


@pytest.mark.parametrize('field', ['lidar', 'lidar_points', 'world_pose', 'map', 'oracle_goal', 'position', 'mesh'])
def test_sensor_boundary_rejects_privileged_fields(config, field):
    f = frame(config)
    packet = dict(rgb=f.rgb, depth_m=f.depth_m, time_s=0., rgb_time_s=0., depth_time_s=0., sequence=0)
    packet[field] = []
    with pytest.raises(ValueError, match='Only RGB-D'): RGBDFrame.from_arrays(packet, config)


def test_mm_depth_and_invalid_are_not_far_free_returns():
    decoded = depth_from_mm(np.array([[0, 1234]], np.uint16))
    assert np.isnan(decoded[0, 0]); assert decoded[0, 1] == pytest.approx(1.234)
    with pytest.raises(ValueError): depth_from_mm(np.array([[1]], np.uint8))


def test_sync_rejection(config):
    f = frame(config)
    with pytest.raises(ValueError, match='Unsynchronized'):
        RGBDFrame(f.rgb, f.depth_m, 0., .05, 0., 0).validate(config)


def test_pixel_centers_and_mount(config):
    f = frame(config, depth=np.nan); f.depth_m[240, 320] = 2.
    points = project_depth(f.depth_m, config['camera'])
    assert points.shape == (1, 3)
    assert points[0, 0] == pytest.approx(1/config['camera']['K'][0][0])
    assert points[0, 1] == pytest.approx(1/config['camera']['K'][1][1])
    e = base_from_optical(config['camera'])
    assert np.allclose(e[:3, 3], [.13, 0, .98])
    assert np.linalg.det(e[:3, :3]) == pytest.approx(1.)


def test_current_camera_has_near_floor_blindness(config):
    view = camera_visibility(config['camera'])
    assert view['hfov_deg'] == pytest.approx(87.)
    assert 70 < view['vfov_deg'] < 72
    assert .80 < view['nearest_floor_from_optical_center_m'] < .83


@pytest.mark.parametrize('invalid', [0., np.nan, np.inf, -1., 100.])
def test_invalid_depth_cannot_clear_voxels(config, invalid):
    grid = small_grid(config); grid.integrate(frame(config, invalid), np.zeros(3))
    assert not grid.layers()[0].any(); assert not np.isfinite(grid.free_at).any()


def test_high_visible_ray_does_not_prove_low_column_or_rear(config):
    grid = small_grid(config); grid.integrate(frame(config, 3.), np.zeros(3))
    heights = np.isfinite(grid.free_at).sum(axis=2)
    cell = grid.cells([.5, 0.])
    assert 0 < heights[tuple(cell)] < len(grid.z)
    assert not grid.layers()[0][tuple(cell)]
    rear = grid.cells([-.5, 0.])
    assert heights[tuple(rear)] == 0


def test_single_invalid_pixel_withholds_full_voxel_proof(config):
    grid = small_grid(config)
    world = np.array([[1.5, 0, .7]])
    camera_from_map = np.linalg.inv(base_from_optical(config['camera']))
    depth = frame(config, 3.).depth_m
    assert grid._whole_voxels_before_depth(world, camera_from_map, depth)[0]
    point = transform(world, camera_from_map)[0]; k = np.asarray(config['camera']['K'])
    u = int(round(k[0, 0]*point[0]/point[2]+k[0, 2]-.5))
    v = int(round(k[1, 1]*point[1]/point[2]+k[1, 2]-.5))
    depth[v, u] = np.nan
    assert not grid._whole_voxels_before_depth(world, camera_from_map, depth)[0]


def test_overhead_or_table_height_obstacle_blocks_full_column(config):
    grid = small_grid(config); grid.time = 0.; grid.free_at.fill(0)
    cell = grid.cells([.4, 0]); z = int((.9-grid.p['z_min_m'])/grid.z_resolution)
    grid.occupied[cell[0], cell[1], z] = True
    assert not grid.layers()[0][tuple(cell)]
    assert grid.layers()[1][tuple(cell)]
    assert not DepthSweep(grid).batch_poses([[.2, 0, 0]])[0]
    grid.free_at.fill(1.); grid.time = 1.
    assert grid.layers()[1][tuple(cell)]  # Repeated free observations cannot erase it in V1.


def test_free_space_ages_to_unknown_obstacles_do_not_expire(config):
    grid = small_grid(config); grid.time = 0.; grid.free_at.fill(0)
    grid.occupied[0, 0, -1] = True
    assert grid.layers()[0].any()
    grid.time = 4.
    assert not grid.layers()[0].any(); assert grid.layers()[1][0, 0]


def test_unknown_near_field_forbids_both_rotation_and_reverse(config):
    grid = small_grid(config); grid.integrate(frame(config, 3.), np.zeros(3))
    checker = DepthSweep(grid)
    assert not leased_motion_safe(checker, np.zeros(3), [0, 0], [0, .2])
    assert not leased_motion_safe(checker, np.zeros(3), [0, 0], [-.03, 0])
    assert not grid.layers()[0][tuple(grid.cells([-.4, 0]))]


def test_known_map_lease_certifies_motion_and_rejects_intersecting_obstacle(config):
    grid = small_grid(config); grid.time = 0.; grid.free_at.fill(0)
    checker = DepthSweep(grid)
    assert leased_motion_safe(checker, np.zeros(3), [0, 0], [.15, .3])
    cell = grid.cells([.32, .1]); grid.occupied[cell[0], cell[1], 10] = True
    assert not leased_motion_safe(checker, np.zeros(3), [0, 0], [.15, .3])


def test_coverage_counts_real_valid_frusta_and_resets_after_translation(config):
    coverage = ViewCoverage(config)
    coverage.update(frame(config, np.nan), np.zeros(3), True)
    assert coverage.fraction == 0
    coverage.update(frame(config, 3., .1, 1), np.zeros(3), True)
    assert 0 < coverage.fraction < .4
    before = coverage.fraction
    coverage.update(frame(config, 3., .2, 2), np.array([0, 0, math.pi]), False)
    assert coverage.fraction == before  # Commanded/moving orientation earns no stationary view.
    coverage.update(frame(config, np.nan, .3, 3), np.array([.03, 0, math.pi]), True)
    assert coverage.fraction == 0


def test_coverage_can_complete_from_actual_stopped_views(config):
    coverage = ViewCoverage(config)
    for i, yaw in enumerate(np.linspace(0, 2*np.pi, 15)[:-1]):
        coverage.update(frame(config, 3., i*.1, i), np.array([0, 0, yaw]), True)
    assert coverage.fraction == 1.


def synthetic_motion(config, bad_depth=False):
    tracker = RGBDOdometry(config); rng = np.random.default_rng(42)
    k = tracker.k; n = 180
    uv = rng.uniform([70, 70], [570, 410], (n, 2)); z = rng.uniform(1.1, 3., n)
    points = np.column_stack(((uv[:, 0]-k[0, 2])*z/k[0, 0], (uv[:, 1]-k[1, 2])*z/k[1, 1], z))
    expected = np.array([.02, 0, .035]); e = tracker.extrinsic
    current_from_old = np.linalg.inv(e) @ np.linalg.inv(pose_matrix(expected)) @ e
    following = transform(points, current_from_old)
    new_uv = following[:, :2]/following[:, 2, None]*np.diag(k)[:2]+k[:2, 2]
    desc = rng.integers(0, 256, (n, 32), np.uint8)
    old = frame(config, 2.); new = frame(config, 2., .1, 1)
    for (u, v), depth in zip(uv, z): old.depth_m[int(round(v)), int(round(u))] = depth
    for (u, v), depth in zip(new_uv, following[:, 2]): new.depth_m[int(round(v)), int(round(u))] = depth + (.3 if bad_depth else 0)
    features = [(list(cv2.KeyPoint(float(u), float(v), 7) for u, v in uv), desc),
                (list(cv2.KeyPoint(float(u), float(v), 7) for u, v in new_uv), desc)]
    tracker._features = lambda _: features.pop(0)
    return tracker, old, new, expected


def test_rgbd_localization_recovers_measured_metric_motion_without_pose_input(config):
    cv2.setRNGSeed(0)
    tracker, old, new, expected = synthetic_motion(config)
    assert tracker.step(old).tracked
    estimate = tracker.step(new)
    assert estimate.tracked, estimate.reason
    assert np.allclose(estimate.pose, expected, atol=.002)


def test_inconsistent_metric_depth_does_not_advance_tracking_reference(config):
    tracker, old, new, _ = synthetic_motion(config, True)
    assert tracker.step(old).tracked
    before = tracker.reference
    estimate = tracker.step(new)
    assert not estimate.tracked and estimate.reason == 'rgbd_metric_depth_inconsistent'
    assert tracker.reference is before and np.all(tracker.pose == 0)


def test_low_texture_rgbd_never_borrows_radar_tracking(config):
    tracker = RGBDOdometry(config)
    result = tracker.step(frame(config))
    assert not result.tracked and result.reason == 'insufficient_rgbd_features'
    with pytest.raises(ValueError): tracker.step(frame(config))


def test_vertical_station_plane_rejects_horizontal_cutting_board_top(config):
    rng = np.random.default_rng(9); p = config['docking']
    points = np.column_stack((np.full(200, 1.5), rng.uniform(-.3, .3, 200), rng.uniform(.3, .9, 200)))
    result = vertical_plane(points, p)
    assert result is not None and abs(result[1][0]) > .99
    tabletop = np.column_stack((rng.uniform(1., 1.6, 200), rng.uniform(-.3, .3, 200), np.full(200, .85)))
    assert vertical_plane(tabletop, p) is None


def test_semantic_confirmation_requires_unique_current_frames_and_live_depth(config):
    target = TargetTracker(config, 'board')
    assert not target.confirmed(0)
    target.fix = dict(center=np.array([1.5, 0, .85]), surface=np.array([1.2, 0, .7]),
                      normal=np.array([-1., 0]), time_s=1., sequence=2)
    target.observations = [(0, 0.), (1, .5), (2, 1.)]
    assert target.confirmed(1.)
    assert not target.confirmed(2.1)
    assert target.goal()[0] == pytest.approx(1.2-.2775-.20)


def packet(epoch='test', source=0., stage=1, command=(.15, 0)):
    return dict(method_revision='rgbd-v1', epoch=epoch, observation_time_s=source,
        valid_for_s=.2, command_vw=list(command), stage=stage, lidar_used=False, oracle_used=False)


def test_receiver_expiry_brakes_independently_of_inference_and_rejects_duplicates(config):
    receiver = CameraReceiver(config, 'test')
    assert receiver.offer(packet(), 0.)
    assert not receiver.offer(packet(), 0.)
    velocities = [receiver.tick(i/30, 0., 0.) for i in range(16)]
    assert max(v[0] for v in velocities) > 0
    assert np.allclose(velocities[-1], 0)
    assert not receiver.offer(packet(source=.1), .5)
    assert not receiver.offer(packet(epoch='old', source=.5), .5)


@pytest.mark.parametrize('stage', [2, 3])
def test_receiver_forbids_reverse_after_startup(config, stage):
    assert not CameraReceiver(config, 'test').offer(packet(stage=stage, command=(-.03, 0)), 0.)


@pytest.mark.parametrize('command', [(1., 0), (0, 2.), (float('nan'), 0)])
def test_receiver_rejects_unbounded_velocity(config, command):
    assert not CameraReceiver(config, 'test').offer(packet(command=command), 0.)


def test_receiver_ramp_cannot_be_accelerated_by_ticking_faster(config):
    receiver = CameraReceiver(config, 'test'); receiver.tick(0, 0, 0)
    with pytest.raises(ValueError): receiver.tick(.001, 0, 0)


def test_three_stage_transitions_and_arrival_need_fresh_stationary_observations(config):
    policy = DepthPolicy(config, 'fridge')
    policy.started = 0; policy.coverage.covered[:] = True
    assert np.all(policy._startup(frame(config), np.zeros(3), np.zeros(2), True) == 0)
    assert policy.stage == 2
    policy.target.fix = dict(center=np.array([.5, 0, .85]), surface=np.array([.4775, 0, .7]),
        normal=np.array([-1., 0]), time_s=1., sequence=2)
    policy.target.mask_center = .5; policy.target.observations = [(0, 0.), (1, .5), (2, 1.)]
    policy._travel(frame(config, 2., 1., 10), np.zeros(3), True)
    assert policy.stage == 3
    policy._align(frame(config, 2., 1., 11), np.zeros(3), True)
    policy._align(frame(config, 2., 1.4, 12), np.zeros(3), True)
    assert not policy.terminal  # Reusing the same target frame cannot confirm arrival.
    policy.target.fix['sequence'] = 3; policy.target.fix['time_s'] = 1.5
    policy._align(frame(config, 2., 1.5, 13), np.zeros(3), True)
    assert policy.terminal and policy.status == 'arrived_rgbd_confirmed'


def test_default_radar_and_all_frozen_sources_are_unchanged():
    workspace = Path(__file__).resolve().parents[2]
    before = json.loads((workspace/'our_method/docs/v8final_registration_20261029/before_manifest.json').read_text())
    hashes = before['frozen_runtime_source_sha256']; assert len(hashes) == 126
    for name, sha in hashes.items():
        assert hashlib.sha256((workspace/'our_method'/name).read_bytes()).hexdigest() == sha
    assert (workspace/'our_method/config/method.json').read_bytes() == (workspace/'our_method/config/method_v8final.json').read_bytes()
    assert json.loads((workspace/'our_method/config/method.json').read_text())['method_revision'] == 'v8final'
