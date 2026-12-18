import numpy as np
from rgbnav.dashboard import source_index, square_bounds, map_image, projection


def test_video_alignment_never_uses_a_future_online_frame():
    times = [0., .1, .3]
    assert source_index(times, .2) == 1
    assert source_index(times, .3) == 2
    assert source_index(times, .6) == 2  # Held output at the end, not fabricated.
    assert source_index([.1], 0.) == -1


def test_map_projection_keeps_world_orientation_and_unknown_regions():
    snapshot = dict(known=np.array([[True, False], [False, True]]),
        occupied=np.array([[False, False], [False, True]]),
        origin=np.zeros(2), resolution=np.array(1.))
    image = np.asarray(map_image(snapshot, (np.zeros(2), np.array([2., 2.]))))
    assert np.array_equal(image[20, 280], [220, 65, 62])  # +x,+y at top right.
    assert np.array_equal(image[190, 40], [230, 233, 236])
    assert np.array_equal(image[20, 40], [68, 73, 82])
    project = projection((np.zeros(2), np.array([2., 2.])))
    assert project([0., 2.]) == (0., 0.)


def test_constant_map_bounds_preserve_metric_aspect():
    lo, hi = square_bounds(np.array([[0., 0.], [1., 1.]]))
    assert np.isclose((hi[0]-lo[0])/(hi[1]-lo[1]), 320/214)
