import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import pytest
from rgbnav.relative_pose import StationVision, matrix, project, goal_error
from rgbnav.terminal_refinement import StationScan, TerminalMPC, servo
from rgbnav.curvature_map import advance

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT/'config/method_r16_final.json').read_text())


def test_scan_estimator_matches_existing_reference_geometry():
    import sys
    sys.path.insert(0, str(ROOT.parent/'wam_nav'))
    from wamnav.fine_refinement import ReferenceGeometry, nominal
    old = ReferenceGeometry(CONFIG, np.full(500, np.nan))
    new = StationScan(CONFIG, np.full(500, np.nan))
    rng = np.random.default_rng(8)
    ranges = rng.uniform(.05, 6., 500)
    ranges[::11] = np.nan
    np.testing.assert_equal(old.points(ranges), new.points(ranges))
    for pose in rng.uniform(-.2, .2, (30, 3)):
        np.testing.assert_allclose(servo(goal_error(pose)), nominal(goal_error(pose)))


def test_visual_refinement_recovers_metric_pose_with_outliers():
    # Test real projection/robust optimization with deterministic correspondences;
    # image matching is exercised separately by the physical pilot.
    from rgbnav.geometry import base_from_camera, camera_intrinsics
    rng = np.random.default_rng(5)
    visual = StationVision.__new__(StationVision)
    visual.K = camera_intrinsics(CONFIG['camera'])
    visual.extrinsic = base_from_camera(CONFIG['camera'])
    visual.points = np.c_[rng.uniform(.7, 2., 120), rng.uniform(-.5, .5, 120), rng.uniform(.4, 1.4, 120)]
    actual = np.array([.08, -.05, .06])
    pixels, _ = project(visual.points, actual, visual.extrinsic, visual.K)
    pixels += rng.normal(0, .15, pixels.shape)
    pixels[:12] += rng.uniform(-15, 15, (12, 2))
    class Key:
        def __init__(self, pt): self.pt = pt
    class Match:
        def __init__(self, index): self.queryIdx = self.trainIdx = index
    visual.descriptors = np.zeros((120, 128), np.float32)
    visual.detect = lambda image: ([Key(p) for p in pixels], visual.descriptors)
    visual.matches = lambda source, target: [Match(i) for i in range(120)]
    scan = actual + [.02, -.01, .015]
    fused, info = visual.estimate(np.zeros((480, 640, 3), np.uint8), scan)
    assert info['accepted'], info
    assert np.linalg.norm(fused-actual) < .007
    # A blank reference cannot invent a zero-error pose.
    blank = StationVision(CONFIG, np.zeros((3, 480, 640, 3), np.uint8), [np.zeros(3)]*3)
    pose, info = blank.estimate(np.zeros((480, 640, 3), np.uint8), scan)
    assert not info['accepted']
    np.testing.assert_equal(pose, scan)


def test_triangulation_uses_scan_measured_transforms():
    # Synthetic keypoints exercise triangulation and frame conventions.
    from rgbnav.geometry import base_from_camera, camera_intrinsics
    import cv2
    rng = np.random.default_rng(13)
    xyz = np.c_[rng.uniform(.5, 1.5, 80), rng.uniform(-.3, .3, 80), rng.uniform(.5, 1.1, 80)]
    poses = [np.zeros(3), np.array([-.12, .02, .04]), np.array([-.18, -.03, -.03])]
    K, ext = camera_intrinsics(CONFIG['camera']), base_from_camera(CONFIG['camera'])
    original = StationVision.detect
    original_matches = StationVision.matches
    class Match:
        def __init__(self, index): self.queryIdx = self.trainIdx = index
    try:
        frames = iter(poses)
        def detect(self, image):
            pixels, _ = project(xyz, next(frames), ext, K)
            return [cv2.KeyPoint(float(x), float(y), 1.) for x, y in pixels], np.eye(80, 128, dtype=np.float32)
        StationVision.detect = detect
        StationVision.matches = lambda self, a, b: [Match(i) for i in range(80)]
        visual = StationVision(CONFIG, [None]*3, poses)
    finally:
        StationVision.detect, StationVision.matches = original, original_matches
    assert len(visual.points) >= 60
    # Returned points follow sorted reference feature indices.
    np.testing.assert_allclose(visual.points, xyz, atol=1e-4)


def test_mpc_reduces_lateral_pose_error_and_respects_limits():
    mpc = TerminalMPC()
    start = np.array([-.10, .09, -.15])
    command, info = mpc.command(start, np.zeros(2))
    poses, controls = mpc.rollout(start, np.zeros(2), mpc.plan)
    assert abs(command[0]) <= .1 and abs(command[1]) <= .6
    assert np.max(abs(controls[:, 0])) <= .1+1e-9
    assert np.max(abs(controls[:, 1])) <= .6+1e-9
    assert np.linalg.norm(poses[-1, :2]) < .03
    assert abs(poses[-1, 2]) < .06


def test_rpc_rejects_oracle_fields_and_repeated_time():
    spec = importlib.util.spec_from_file_location('relative_service', ROOT/'scripts/serve_relative_refinement.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    session = module.Session(CONFIG)
    with pytest.raises(ValueError, match='teaching'):
        session.reset('visual_mpc', dict(goal_xy=np.zeros(2)))
    session.last = .2
    arrays = dict(rgb=None, lidar_ranges_m=None, wheel_vw=None, applied_vw=None)
    with pytest.raises(ValueError, match='Noncausal'):
        session.step(.2, arrays)
    with pytest.raises(ValueError, match='sensor'):
        session.step(.3, dict(arrays, world_pose=np.zeros(3)))
