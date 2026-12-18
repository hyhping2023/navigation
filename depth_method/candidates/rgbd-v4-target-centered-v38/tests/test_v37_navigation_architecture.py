import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np
import pytest

from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.navigation_core import NavigationPolicy
from rgbd_v4.navigation_track import BasinObservationTrack
from rgbd_v4.staging_plan import resolve
from rgbd_v4.target import base_points
from test_v4_target_centered import setup_track
from test_v4_basin_observation import bootstrap, send


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import rgbd_v4.navigation_core as module
    return load_nav3d(Path(module.__file__).parents[1] / 'config/femto_depth_v4_target_centered_v37.json')


@pytest.fixture
def policy(config):
    p = NavigationPolicy(config, 'sink')
    yield p
    p.shutdown()


def cloud(width=.4):
    y, z = np.meshgrid(np.linspace(-width, width, 41), np.linspace(.5, .8, 21))
    return np.column_stack((np.ones(y.size), y.ravel(), z.ravel()))


def make_track(config, width=.4):
    original, frame, mask = setup_track(config, cloud(width))
    track = BasinObservationTrack(config, 'sink', original.adapter, original.odometry)
    return track, frame, mask


def checkpoint(policy, track, frame):
    policy.target, policy.odometry = track, track.odometry
    policy.odometry.correction_revision = 0
    policy.stage, policy.phase = 2, 'transit'
    policy.transfer_state, policy.transfer_observe_since = 'observe', 1.
    policy._update_transfer_observation(SimpleNamespace(sequence=16, time_s=1.6), np.zeros(3), True)


def test_current_backends_constructed_once(config):
    calls = {'odometry': set(), 'map': set(), 'target': set()}
    suffixes = {'rgbd_v3/localization.py': 'odometry',
                'rgbd_v3/incremental_map.py': 'map', 'rgbd_v4/target.py': 'target'}
    def trace(frame, event, arg):
        if event == 'call' and frame.f_code.co_name == '__init__':
            for suffix, category in suffixes.items():
                if frame.f_code.co_filename.endswith(suffix):
                    calls[category].add(id(frame.f_locals['self']))
    sys.setprofile(trace)
    try:
        p = NavigationPolicy(config, 'sink')
    finally:
        sys.setprofile(None)
    try:
        assert all(len(ids) == 1 for ids in calls.values()), calls
        assert id(p.odometry) in calls['odometry'] and id(p.grid) in calls['map']
        assert p.local_edge is p.edge and not p.local_edge.ready(1.)
    finally:
        p.shutdown()


def test_goal_reset_keeps_map_and_selects_one_correct_tracker(policy):
    original_map, original_slam = policy.grid, policy.odometry
    policy.reset_goal_observation('board')
    assert type(policy.target).__name__ == 'WorkareaViewTrack'
    assert type(policy.confirmation).__name__ == 'Confirmation'
    policy.reset_goal_observation('sink')
    assert isinstance(policy.target, BasinObservationTrack)
    assert type(policy.confirmation).__name__ == 'BasinConfirmation'
    assert policy.grid is original_map and policy.odometry is original_slam


def test_one_complete_frame_uses_one_measurement_and_projection(config, monkeypatch):
    t, f, mask = make_track(config)
    projection = t.adapter.project
    projected = []
    t.adapter.project = lambda frame: (projected.append(frame.sequence), projection(frame))[1]
    from rgbd_v4.associated_surface import SurfaceMeasurement
    original = SurfaceMeasurement.update_native
    measured = []
    def measure(self, *args, **kwargs):
        measured.append(args[0].sequence)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(SurfaceMeasurement, 'update_native', measure)
    t.view_refresh_allowed_since_s = 1.
    send(t, f, mask, 10, 1.)
    assert projected == measured == [10]
    assert t.whole_mask_surface['sequence'] == 10
    assert t.fix is None


def test_checkpoint_commits_measured_reference_before_completion(config, policy):
    t, f, mask = make_track(config)
    bootstrap(t, f, mask)
    checkpoint(policy, t, f)
    assert not policy.transfer_required and policy.transfer_state == 'complete'
    assert t.reference_mode == 'front_extent' and t.front_reference is not None
    events = [e['event'] for e in policy.transfer_events]
    assert events.index('basin_reference_committed') < events.index('near_basin_ready')
    assert t.reference['sequence'] == 15 and t.reference['time_s'] == 1.5


def test_shared_measurement_keeps_current_source_pose_across_observation_windows(config):
    t, f, mask = make_track(config)
    bootstrap(t, f, mask)
    center = t.center().copy()
    t.region['pose'] = np.array([.2, .1, .3])
    t.region['point'] = base_points(center[None, :], t.region['pose'])[0]
    t.view_refresh_allowed_since_s = 3.
    assert not send(t, f, mask, 30, 3.)
    assert send(t, f, mask, 35, 3.5)
    np.testing.assert_array_equal(t.source['pose'], np.zeros(3))
    assert t.fix['sequence'] == 35


def test_narrow_surface_has_explicit_frozen_fallback(config, policy):
    t, f, mask = make_track(config, .03)
    bootstrap(t, f, mask)
    checkpoint(policy, t, f)
    assert policy.transfer_state == 'complete'
    assert t.reference_mode == 'stopped_mask_depth' and t.front_reference is None
    assert t.reference is not None
    assert policy.transfer_events[-1]['reference_mode'] == 'stopped_mask_depth'
    old_point, old_time = t.center().copy(), t.reference['time_s']
    t.view_refresh_allowed_since_s = None
    send(t, f, mask, 30, 3.)
    np.testing.assert_array_equal(t.center(), old_point)
    assert t.reference['time_s'] == old_time and t.aim_fix['sequence'] == 30


def test_missing_source_does_not_complete_or_invalidate_plans(config, policy):
    t, f, mask = make_track(config)
    bootstrap(t, f, mask)
    t.surface_source = None
    checkpoint(policy, t, f)
    assert policy.transfer_required and policy.transfer_state == 'observe'
    assert t.reference is None and policy.geometry_version == 0
    assert not policy.transfer_events


class Routes:
    def __init__(self, continuation=True):
        self.continuation = continuation
    def clear(self, *args):
        return True
    def plan(self, a, b):
        if not self.continuation:
            return None
        return np.array([np.asarray(a)[:2], np.asarray(b)[:2]])


def parking(policy, config):
    t, f, mask = make_track(config)
    bootstrap(t, f, mask)
    checkpoint(policy, t, f)
    routes = Routes()
    policy._planning_circle = lambda: routes
    policy._refresh_circle = lambda: routes
    assert policy._select_dock(SimpleNamespace(sequence=17, time_s=1.7), np.zeros(3))
    return routes


def test_basin_parking_is_visible_to_shared_recovery_resolver(policy, config):
    parking(policy, config)
    destination = resolve(policy)
    assert destination is not None and destination['edge_referenced'] is False
    np.testing.assert_allclose(destination['center'], policy.staging_region['center'])
    with patch('rgbd_v4.navigation_core.path_clear', return_value=True):
        assert policy._select_body_recovery(SimpleNamespace(sequence=18, time_s=1.8), np.zeros(3))
    assert policy.recovery.active['continuation_required']
    assert policy.recovery.active['continuation_plan_id'] == destination['plan_id']
    assert policy.recovery.attempts == 0  # Selection is not actual execution.


def test_recovery_cannot_select_an_endpoint_without_target_continuation(policy, config):
    routes = parking(policy, config)
    routes.continuation = False
    with patch('rgbd_v4.navigation_core.path_clear', return_value=True):
        assert not policy._select_body_recovery(SimpleNamespace(sequence=18, time_s=1.8), np.zeros(3))
    assert policy.recovery.active is None


def test_pending_recovery_is_not_bypassed_by_basin_transit(policy):
    policy.stage, policy.phase = 2, 'transit'
    policy.recovery.reject('blocked', 1., np.zeros(3), None, {})
    policy._begin_reobserve = lambda *args: False
    policy._select_dock = lambda *args: pytest.fail('Must handle pending recovery first')
    assert not policy._travel(SimpleNamespace(sequence=20, time_s=2.), np.zeros(3), True).any()
    assert policy.status == 'v37_wait_for_reobserve'


def test_current_profile_is_flat_and_numerically_unchanged(config):
    import rgbd_v4.navigation_profile as module
    path = Path(module.__file__)
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.parse(path.read_text()).body)
    previous = json.loads((path.parents[1] / 'config/femto_depth_v4_target_centered_v36.json').read_text())
    profile = dict(module.PROFILE, revision=previous['v4']['revision'])
    assert profile == previous['v4'] and module.SETTINGS == previous['operable']
