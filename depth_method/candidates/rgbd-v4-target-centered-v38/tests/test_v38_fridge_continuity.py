from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4 import fridge_continuity
from rgbd_v4.fridge_continuity import ContinuedFridgeFront, FridgeDepthTrack
from rgbd_v4.navigation_core import NavigationPolicy
from test_v4_target_centered import setup_track


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    profile = Path(fridge_continuity.__file__).parents[1] / 'config/femto_depth_v4_target_centered_v38.json'
    return load_nav3d(profile)


@pytest.fixture
def prior_fridge(config):
    y, z = np.meshgrid(np.linspace(-.25, .25, 31), np.linspace(.85, 1.15, 21))
    points = np.column_stack([np.ones(y.size), y.ravel(), z.ravel()])
    old, frame, mask = setup_track(config, points)
    track = FridgeDepthTrack(config, 'fridge', old.adapter, old.odometry)
    pose = np.zeros(3)
    frame.depth_time_s = frame.time_s = 1.0
    frame.sequence = 10
    track.view_refresh_allowed_since_s = 1.0
    assert not track.update_native(frame, pose, [dict(mask=mask, score=.99)])
    assert track.confirmed_surface is None
    frame.depth_time_s = frame.time_s = 1.5
    frame.sequence = 15
    assert track.update_native(frame, pose, [dict(mask=mask, score=.99)])
    assert track.confirmed_surface['sequence'] == 15
    frame.sequence, frame.time_s, frame.depth_time_s = 50, 5., 5.
    return track, frame, pose, points


def test_only_fridge_dispatches_to_depth_reuse(config):
    policy = NavigationPolicy(config, 'fridge')
    try:
        assert isinstance(policy.target, FridgeDepthTrack)
        assert isinstance(policy.local_edge, ContinuedFridgeFront)
        policy.reset_goal_observation('board')
        assert not isinstance(policy.target, FridgeDepthTrack)
        policy.reset_goal_observation('sink')
        assert not isinstance(policy.target, FridgeDepthTrack)
        policy.reset_goal_observation('fridge')
        assert policy.target.confirmed_surface is None
    finally:
        policy.shutdown()


def test_depth_support_preserves_semantic_time_and_original_reference(prior_fridge, monkeypatch):
    track, frame, pose, points = prior_fridge
    monkeypatch.setattr(fridge_continuity, 'depth_surface_samples', lambda *args, **kw: (points, None))
    track.depth_control = True
    assert track.observe_depth(frame, pose)
    assert track.live(pose, frame.time_s)['identity_source_sequence'] == frame.sequence
    assert track.live(pose, frame.time_s)['source_sequence'] == 15
    assert track.identity_seen_s == 1.5
    assert not track.live(pose + [.01,0.,0.], frame.time_s)['valid']
    assert not track.live(pose, frame.time_s + .1)['valid']


@pytest.mark.parametrize('defect', ['background', 'unsynchronized', 'unconfirmed'])
def test_depth_fallback_rejects_unsupported_or_unbound_observations(prior_fridge, monkeypatch, defect):
    track, frame, pose, points = prior_fridge
    if defect == 'unsynchronized':
        frame.depth_time_s -= 1.
    elif defect == 'unconfirmed':
        track.confirmed_surface = None
    else:
        points = points + [.12, 0., 0.]
    monkeypatch.setattr(fridge_continuity, 'depth_surface_samples', lambda *args, **kw: (points, None))
    track.depth_control = True
    assert not track.observe_depth(frame, pose)
    assert not track.live(pose, frame.time_s)['valid']


def test_old_front_requires_current_depth_on_same_plane(prior_fridge, monkeypatch):
    track, frame, pose, points = prior_fridge
    monkeypatch.setattr(fridge_continuity, 'depth_surface_samples', lambda *args, **kw: (points, None))
    stopped = ContinuedFridgeFront(track.config, track.adapter, track.odometry, None, track)
    stopped.reference = SimpleNamespace(current=lambda: dict(point=np.array([1.,0.]), yaw=0.,
        time_s=2., confirmations=track.op['edge_confirmation_frames']))
    track.depth_control = True
    assert not stopped.ready(frame.time_s)
    assert track.observe_depth(frame, pose)
    assert stopped.ready(frame.time_s)
    assert not stopped.ready(frame.time_s + .1)
    # It is within the identity association radius but outside the front residual band.
    points = points + [.03,0.,0.]
    assert track.observe_depth(frame, pose)
    assert not stopped.ready(frame.time_s)
