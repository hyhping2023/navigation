import unittest

import numpy as np

from rgbd import register_depth


class RegistrationTests(unittest.TestCase):
    def test_identity_and_nearest_surface(self):
        depth = np.array([[1, 0], [np.inf, 2]], dtype=float)
        intrinsic = [1.0, 1.0, 0.5, 0.5]
        np.testing.assert_allclose(
            register_depth(depth, intrinsic, intrinsic, np.eye(4), (2, 2)),
            [[1, 0], [0, 2]],
        )
        # Two input pixels project to one output pixel: keep the nearer one.
        out = register_depth(np.array([[2.0, 1.0]]), [1, 1, 0, 0],
                             [.1, 1, 0, 0], np.eye(4), (1, 1))
        self.assertEqual(out[0, 0], 1)


if __name__ == "__main__":
    unittest.main()
