import unittest
import numpy as np
from .u2_push import locate, Arm


class U2Tests(unittest.TestCase):
    def image(self, ring_depth=True):
        k = [200, 200, 120, 80]
        t = np.eye(4)
        t[:3, :3] = np.diag([1, -1, -1])
        t[2, 3] = 1.0
        y, x = np.indices((160, 240))
        ring = np.hypot(x - 170, y - 80)
        rgb = np.full((160, 240, 3), 18, dtype=np.uint8)
        rgb[(ring >= 24) & (ring <= 27)] = [0, 80, 180]
        plate = np.hypot(x - 75, y - 80) <= 25
        rgb[plate] = 180
        d = np.full(plate.shape, 1000.0, dtype=float)
        d[plate] = 980
        if not ring_depth:
            d[(ring >= 24) & (ring <= 27)] = 0
        d[::2, :] = 0
        return rgb, d * 0.001, k, t

    def test_public_pixel_measurement_plausible_with_sparse_ring_depth(self):
        for sparse in (True, False):
            p, r, radius, z, _ = locate(*self.image(sparse))
            np.testing.assert_allclose(p, [-0.2205, 0], atol=0.015)
            np.testing.assert_allclose(r, [0.25, 0], atol=0.01)
            self.assertTrue(0.11 < radius < 0.14)
            self.assertAlmostEqual(z, 0, places=3)

    def test_missing_depth_cannot_recover_metric_scene(self):
        rgb, d, k, t = self.image()
        d[:] = 0
        with self.assertRaises(ValueError):
            locate(rgb, d, k, t)


class OcclusionTests(U2Tests):
    def test_hidden_goal_is_reused_only_from_prior_camera_measurement(self):
        rgb, depth, k, t = self.image()
        p, r, radius, z, h = locate(rgb, depth, k, t)
        rgb[:, :, 2] = rgb[:, :, 0]
        p2, r2, _, _, _ = locate(rgb, depth, k, t, prior=(r, radius, z, h))
        np.testing.assert_allclose(p, p2, atol=0.003)
        np.testing.assert_allclose(r, r2)
