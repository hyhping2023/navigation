from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]
DEPTH = SOURCE.parents[2]
PARENT = DEPTH / 'releases/rgbd-v4final/source'
V5 = DEPTH / 'releases/rgbd-v5final/source/depth_method'
sys.path[:0] = [str(SOURCE), str(PARENT / 'depth_method'), str(PARENT / 'our_method'), str(V5)]
from rgbd_v6.lift import Exposure, LiftProfile, LiftSample, base_motion, capture_height, config_for_v6, optical_extrinsic
from rgbd_v6.depth_display import color_depth
from rgbd_v6.perception import HeightAwareSemanticMemory, LocalRayEvidence
from rgbdnav.contracts import pose_matrix


CAMERA = dict(width=3, height=3, K=[[2., 0., 1.5], [0., 2., 1.5], [0., 0., 1.]],
              pixel_center_offset=.5, depth_min_m=.25, depth_max_m=2.88,
              pitch_down_deg=35., mount_position_base_m=[.13, 0., .98])


class TestAdaptiveLift(unittest.TestCase):
    def setUp(self):
        self.profile = LiftProfile(.98, 1.28)

    def test_high_for_search_and_controlled_descent(self):
        p = self.profile
        self.assertEqual(p.height_reference(None, None), 1.28)
        self.assertEqual(p.height_reference(2., .88), 1.28)
        self.assertAlmostEqual(p.height_reference(.62, .88), 1.10566, places=5)
        self.assertAlmostEqual(p.next_height(1.28, .5, target=(.62, .88)), 1.265)
        self.assertEqual(p.next_height(1.28, .5, target=(.62, .88), hold=True), 1.28)
        self.assertEqual(p.height_reference(.46, .66), .98)

    def test_simulated_travel_follows_shoulder_mount_reference(self):
        config = config_for_v6({'camera': CAMERA, 'development': {'rgb': {}}})
        profile = LiftProfile.for_camera(config)
        self.assertAlmostEqual(profile.low_m, .9594221711)
        self.assertAlmostEqual(profile.high_m, 1.50)
        self.assertAlmostEqual(profile.high_m - profile.low_m, .5405778289)
        self.assertEqual(profile.height_reference(None, None), profile.high_m)

    def test_interpolation_has_no_stale_or_extrapolated_measurement(self):
        low, high = LiftSample(1., 1.), LiftSample(1.05, 1.002)
        self.assertAlmostEqual(capture_height(1.025, low, high, self.profile), 1.001)
        for other in [LiftSample(1.3, 1.01), LiftSample(1.01, 1.01), LiftSample(1.05, 1.5)]:
            with self.assertRaises(ValueError):
                capture_height(1.025, low, other, self.profile)

    def test_optical_motion_is_compensated_for_each_capture(self):
        old = optical_extrinsic(CAMERA, .98)
        current = optical_extrinsic(CAMERA, 1.28)
        for expected in [np.eye(4), pose_matrix([.15, -.07, .31])]:
            measured = np.linalg.inv(expected @ current) @ old
            np.testing.assert_allclose(base_motion(measured, old, current), expected, atol=1e-12)

    def test_ray_origin_moves_and_invalid_depth_remains_unknown(self):
        depth = np.full((3, 3), np.nan)
        depth[1, 1] = 1.
        frame = SimpleNamespace(sequence=9, depth_time_s=.1, rgb_time_s=.11, depth_m=depth)
        capture = Exposure(9, .1, .11, 1.2, 1.1997)
        start, points = capture.rays(frame, CAMERA, [0., 0., 0.])
        self.assertAlmostEqual(start[2], 1.2)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0, 2], 1.2 - np.sin(np.deg2rad(35)))
        frame.sequence += 1
        with self.assertRaises(ValueError):
            capture.rays(frame, CAMERA, [0., 0., 0.])

    def test_second_view_cannot_clear_existing_hit(self):
        grid = LocalRayEvidence([0., 0.], .1, 20, (.05, 1.35))
        start = [.01, .03, .50]
        grid.integrate(start, np.array([[.51, .03, .50]]))
        grid.integrate(start, np.array([[.99, .03, .60]]))
        self.assertTrue(grid.hit[5, 0])
        self.assertFalse(grid.free_evidence()[5, 0])
        self.assertFalse(grid.free_evidence()[16, 0])

    def test_depth_color_has_fixed_near_far_and_invalid_values(self):
        pixels = np.array([[.25, 1.5, 2.88, 0., 3., np.inf, np.nan]])
        colors = color_depth(pixels, .25, 2.88)
        np.testing.assert_array_equal(colors[0, 0], [253, 231, 37])
        np.testing.assert_array_equal(colors[0, 2], [68, 1, 84])
        self.assertFalse(colors[0, 3:].any())
        np.testing.assert_array_equal(colors[0, 1], color_depth(np.array([[1.5]]), .25, 2.88)[0, 0])

    def test_survey_keeps_distinct_instances_and_direction_only_hints(self):
        config = {
            'camera': CAMERA,
            'perception': {'threshold': .45, 'min_mask_pixels': 1},
            'development': {
                'rgb': {'width': 3, 'height': 3, 'hfov_deg': 80., 'vfov_deg': 51., 'pitch_down_deg': 29.},
                'stage2_navigation': {'v4': {'minimum_depth_points': 1, 'instance_association_radius_m': .4},
                                      'operable': {'transfer_observation_radius_m': 1.5}},
            },
        }
        memory = HeightAwareSemanticMemory(config)
        depth = np.full((3, 3), np.nan)
        depth[1, 1] = 1.
        frame = SimpleNamespace(sequence=1, rgb_time_s=1., depth_time_s=1.,
                                rgb=np.zeros((3, 3, 3)), depth_m=depth)
        exposure = Exposure(1, 1., 1., 1.5, 1.5)
        px, py, points = memory._project_capture(frame, exposure, np.zeros(3), np.zeros(3))
        np.testing.assert_array_equal(px, [1])
        np.testing.assert_array_equal(py, [1])
        np.testing.assert_allclose(points[0, 2], 1.5 - np.sin(np.deg2rad(35)))
        # Isolate instance association from camera projection. The two chairs
        # are within the association radius and can be distinguished in one frame.
        memory._project_capture = lambda *args: (np.array([0, 1]), np.array([1, 1]),
                                                 np.array([[1., .1, .8], [1., 0., .8]]))
        slam = SimpleNamespace(source_pose=lambda _, pose: pose)
        pose = np.array([.5, .2, 0.])
        items = []
        for col, label in enumerate(['chair', 'chair', 'sink']):
            mask = np.zeros((3, 3), dtype=bool)
            mask[1, col] = True
            items.append(dict(label=label, mask=mask, score=.9))
        kwargs = dict(depth_pose=pose, rgb_pose=pose, anchor=3, slam=slam)
        accepted = memory.observe_survey(frame, exposure, items, **kwargs)
        self.assertEqual([row['metric'] for row in accepted], [True, True, False])
        self.assertEqual(len({row['id'] for row in accepted}), 3)
        self.assertEqual(memory.observe_survey(frame, exposure, items, **kwargs), [])
        with self.assertRaises(ValueError):
            memory.observe_survey(frame, Exposure(0, 1., 1., 1.5, 1.5), items, **kwargs)
        snapshot = memory.snapshot(slam)
        np.testing.assert_allclose(snapshot[0]['center_xy'], [1.5, .3])
        self.assertIsNone(snapshot[2]['center_xy'])
        self.assertEqual(snapshot[2]['view_xy'], pose[:2].tolist())
        frame.sequence = 2
        frame.depth_time_s = frame.rgb_time_s = 2.
        later = memory.observe_survey(frame, Exposure(2, 2., 2., 1.2, 1.2), items, **kwargs)
        self.assertEqual([row['id'] for row in later], [row['id'] for row in accepted])
        self.assertEqual([s['observations'] for s in memory.snapshot(slam)], [2, 2, 2])


if __name__ == '__main__':
    unittest.main()
