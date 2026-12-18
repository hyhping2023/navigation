import math
import numpy as np
import pytest

from femto_dev.navigation import (load_development, NativeAdapter, NativeFrame,
                                 MaskedOdometry, fit_stationary_depth_yaw)
from femto_dev.stationary_yaw import register_stationary_yaw
from rgbdnav.contracts import base_from_optical, pose_matrix


@pytest.fixture
def scene():
    config = load_development()
    camera = config['camera']; ext = base_from_optical(camera)
    v, u = np.mgrid[:camera['height'], :camera['width']]; k = np.asarray(camera['K'])
    rays = np.stack(((u + .5 - k[0, 2]) / k[0, 0],
                     (v + .5 - k[1, 2]) / k[1, 1], np.ones(u.shape)), axis=-1)
    def plane(yaw=0., axis=0, position=1.8):
        transform = pose_matrix([0, 0, yaw]) @ ext
        directions = rays @ transform[:3, :3].T
        with np.errstate(divide='ignore', invalid='ignore'):
            z = (position - transform[axis, 3]) / directions[:, :, axis]
        z[(z < camera['depth_min_m']) | (z > camera['depth_max_m'])] = np.nan
        return z.astype(np.float32)
    return config, ext, plane


@pytest.mark.parametrize('angle', [-.12, -.06, 0., .06, .12])
def test_measured_rotation_both_directions_with_wrong_initial_guess(scene, angle):
    c, ext, plane = scene
    fit = fit_stationary_depth_yaw(plane(), plane(angle), c['camera'], ext,
                                   seed=-math.copysign(.1, angle), yaw_limit=.145)
    assert fit is not None
    assert fit[0] == pytest.approx(angle, abs=.001)
    assert fit[2] <= .015


def test_physical_motion_bound_cannot_be_bypassed_by_a_good_match(scene):
    c, ext, plane = scene
    assert fit_stationary_depth_yaw(plane(), plane(.12), c['camera'], ext, yaw_limit=.03) is None


def test_horizontal_floor_has_no_yaw_information(scene):
    c, ext, plane = scene
    assert fit_stationary_depth_yaw(plane(axis=2, position=0),
        plane(.06, axis=2, position=0), c['camera'], ext) is None


def test_rotationally_symmetric_geometry_is_rejected():
    angles = np.linspace(-np.pi, np.pi, 400, endpoint=False)
    points = np.c_[np.cos(angles), np.sin(angles), np.ones(len(angles))]
    normals = points.copy(); normals[:, 2] = 0
    assert register_stationary_yaw(points, points, normals, yaw_limit=.145) is None


def test_two_equally_supported_distinct_rotations_are_rejected():
    yy, zz = np.meshgrid(np.linspace(-.7, .7, 20), np.linspace(.2, 1.5, 10))
    source = np.c_[np.full(yy.size, 1.8), yy.ravel(), zz.ravel()]
    normal = np.tile([1., 0., 0.], (len(source), 1))
    c, s = math.cos(.09), math.sin(.09)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    target = np.vstack([source, source @ rotation])
    normals = np.vstack([normal, normal @ rotation])
    assert register_stationary_yaw(source, target, normals, yaw_limit=.145) is None


@pytest.mark.parametrize('limit', [-.1, np.nan, np.inf, math.pi])
def test_invalid_motion_bounds_reject(limit):
    points = np.ones((100, 3))
    assert register_stationary_yaw(points, points, points, yaw_limit=limit) is None


def setup_frontend(scene):
    c, _, plane = scene; adapter = NativeAdapter(c)
    odometry = MaskedOdometry(c, adapter); odometry.stationary_rotation = True
    odometry.allow_stationary_depth_origin = True
    rgb = np.full((c['development']['rgb']['height'], c['development']['rgb']['width'], 3), 128, np.uint8)
    def frame(sequence, yaw=0., depth=None):
        t = sequence * .1
        return adapter.aligned_depth_grid(NativeFrame(rgb, plane(yaw) if depth is None else depth, t, t, t, sequence))
    return odometry, frame


def test_textureless_wall_initializes_and_tracks_from_measured_depth(scene):
    odometry, frame = setup_frontend(scene)
    first = odometry.step(frame(0))
    assert first.tracked and first.reason == 'depth_yaw_origin_initialized'
    second = odometry.step(frame(1, .06))
    assert second.tracked and second.pose[2] == pytest.approx(.06, abs=.001)


def test_featureless_floor_cannot_bootstrap_stationary_origin(scene):
    odometry, frame = setup_frontend(scene)
    floor = scene[2](axis=2, position=0)
    assert not odometry.step(frame(0, depth=floor)).tracked
    assert odometry.reference is None and not odometry.initialized


def test_depth_origin_is_not_available_to_unconstrained_translation(scene):
    odometry, frame = setup_frontend(scene); odometry.stationary_rotation = False
    assert not odometry.step(frame(0)).tracked
    assert odometry.reference is None


def test_legacy_feature_required_startup_does_not_implicitly_enable_depth_origin(scene):
    odometry, frame = setup_frontend(scene); odometry.allow_stationary_depth_origin = False
    assert not odometry.step(frame(0)).tracked
    assert odometry.reference is None


def test_missing_observation_recovers_against_last_trusted_reference(scene):
    odometry, frame = setup_frontend(scene)
    assert odometry.step(frame(0)).tracked
    reference = odometry.reference
    missing = np.full(scene[2]().shape, np.nan, np.float32)
    rejected = odometry.step(frame(1, depth=missing))
    assert not rejected.tracked and odometry.reference is reference
    recovered = odometry.step(frame(2, .12))
    assert recovered.tracked and recovered.pose[2] == pytest.approx(.12, abs=.001)


def test_expired_reference_is_not_silently_reset(scene):
    odometry, frame = setup_frontend(scene)
    assert odometry.step(frame(0)).tracked
    reference = odometry.reference
    result = odometry.step(frame(6, .12))
    assert not result.tracked and result.reason == 'rgbd_reference_lost_requires_reset'
    assert odometry.reference is reference


def test_wrong_measured_velocity_prior_does_not_become_pose(scene):
    odometry, frame = setup_frontend(scene)
    assert odometry.step(frame(0)).tracked
    odometry._stationary_yaw_rate = -1.2
    result = odometry.step(frame(1, .06))
    assert result.tracked and result.pose[2] == pytest.approx(.06, abs=.001)
