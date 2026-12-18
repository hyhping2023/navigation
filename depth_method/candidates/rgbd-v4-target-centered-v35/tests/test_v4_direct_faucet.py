"""Regressions for direct faucet localization without basin/stand detections."""
import ast
import copy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from femto_dev.semantics import StationSAM
from rgbd_v4.direct_faucet_config import PROFILE, SETTINGS
from rgbd_v4.faucet_entry_config import PROFILE as OLD_PROFILE, SETTINGS as OLD_SETTINGS
from rgbd_v4.direct_faucet_policy import DirectFaucetPolicy
from rgbd_v4.workarea_view import WorkareaViewTrack
from rgbd_v4.surface_edge import SurfaceEdgeReference
from rgbd_v4.associated_surface import AssociatedSurfaceEdge
from rgbd_v4.policy import TargetCenteredPolicy
from rgbdnav.contracts import base_from_optical, transform
from test_v4_target_centered import setup_track


@pytest.fixture
def config(monkeypatch):
    for name in REMOVED_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import rgbd_v4.direct_faucet_policy as module
    return load_nav3d(Path(module.__file__).parents[1] / 'config/femto_depth_v4_target_centered_v26.json')


def track_input(config, count=100):
    old, frame, mask = setup_track(config, np.tile([1., 0., .8], (count, 1)))
    track = WorkareaViewTrack(config, 'sink', old.adapter, old.odometry)
    return track, frame, mask


def send(track, frame, mask, sequence, stamp, pose=(0., 0., 0.)):
    frame.sequence = sequence
    frame.time_s = stamp
    return track.update_native(frame, np.array(pose), [dict(mask=mask, score=.99)])


def pair(track, frame, mask, sequence=10, stamp=1., pose=(0., 0., 0.)):
    track.view_refresh_allowed_since_s = stamp
    assert not send(track, frame, mask, sequence, stamp, pose)
    assert send(track, frame, mask, sequence + 5, stamp + .5, pose)


def test_same_numeric_profile(config):
    assert SETTINGS == OLD_SETTINGS
    assert dict(PROFILE, revision=OLD_PROFILE['revision']) == OLD_PROFILE
    semantic = config['development']['stage2_navigation']['semantic_experiment']
    assert semantic['target_prompts']['sink'] == ['faucet']
    assert 'sink_parts' not in semantic


def test_real_detector_requests_only_faucet_without_basin(config):
    prompts = []
    detector = object.__new__(StationSAM)
    detector.config = copy.deepcopy(config)
    # The actual semantic service explicitly sets this for every V4 job.
    detector.config['development']['stage2_navigation']['target_centered_mode'] = True
    mask = np.zeros((100, 200), bool)
    mask[30:70, 80:120] = True

    def prompt(**kwargs):
        prompts.append(kwargs['prompt'])
        return kwargs['prompt']

    detector.model = SimpleNamespace(
        torch=SimpleNamespace(inference_mode=nullcontext, autocast=lambda *a, **kw: nullcontext(), bfloat16=None),
        processor=SimpleNamespace(set_image=lambda image: {}, set_text_prompt=prompt),
        _decode=lambda *a: [dict(mask=mask, score=.9)])
    result, _ = detector.detect_scene(SimpleNamespace(rgb=np.zeros((100, 200, 3), np.uint8)), 'sink')
    assert prompts == ['faucet']
    assert len(result) == 1 and np.array_equal(result[0]['mask'], mask)
    assert not detector.last_identity_landmarks
    assert 'identity_evidence' not in result[0]


def test_faucet_alone_bootstraps_with_real_depth_and_stopped_pair(config):
    track, frame, mask = track_input(config)
    pair(track, frame, mask)
    assert track.fix['depth_points'] >= 20
    assert track.fix['time_s'] == 1.5
    assert track.association_diagnostics['confirmation_sequences'] == [10, 15]
    assert not hasattr(track, 'faucet_calibration')
    assert 'workarea_calibration_sequence' not in track.fix
    np.testing.assert_allclose(track.center(), track.latest_center())


def test_height_change_does_not_reject_same_horizontal_instance(config):
    track, frame, mask = track_input(config)
    pair(track, frame, mask)
    old = track.center().copy()
    projection = list(track.adapter.project(frame))
    projection[1] = transform(np.tile([1., 0., .95], (100, 1)),
                              np.linalg.inv(base_from_optical(config['camera'])))
    track.adapter.project = lambda frame: tuple(projection)
    pair(track, frame, mask, 30, 3.)
    assert track.fix['time_s'] == 3.5
    assert track.association_diagnostics['accepted']
    assert np.linalg.norm(track.latest_center()[:2] - old[:2]) < track.p['instance_association_radius_m']


@pytest.mark.parametrize('side', ['left', 'right', 'top', 'bottom'])
def test_clipped_faucet_is_only_a_direction_hint(config, side):
    track, frame, mask = track_input(config)
    if side == 'left': mask[30:70, :80] = True
    if side == 'right': mask[30:70, 120:] = True
    if side == 'top': mask[:30, 80:120] = True
    if side == 'bottom': mask[70:, 80:120] = True
    track.view_refresh_allowed_since_s = 1.
    for i in range(3):
        assert not send(track, frame, mask, i + 1, 1. + .5 * i)
    assert track.fix is None and track.region is None
    assert track.association_diagnostics['reason'] == 'cropped_target_bearing_only'


def test_faucet_rgb_without_depth_does_not_pause_exploration(config):
    track, frame, mask = track_input(config, 10)
    track.view_refresh_allowed_since_s = 1.
    assert not send(track, frame, mask, 1, 1.)
    assert track.fix is None and not track.latest_observation['metric_ready']


def test_unstopped_faucet_cannot_commit(config):
    track, frame, mask = track_input(config)
    for i in range(3):
        assert not send(track, frame, mask, i + 1, 1. + i * .5)
    assert track.fix is None
    assert track.latest_observation['metric_ready']


def test_direct_target_still_rejects_different_instance(config):
    track, frame, mask = track_input(config)
    pair(track, frame, mask)
    track.view_refresh_allowed_since_s = 3.
    assert not send(track, frame, mask, 30, 3., (.5, 0., 0.))
    assert track.fix['time_s'] == 1.5
    assert track.rejections[-1]['reason'] == 'different_instance'


def test_one_commit_per_stop_and_current_local_reference(config):
    track, frame, mask = track_input(config)
    pair(track, frame, mask)
    assert not send(track, frame, mask, 20, 2.)
    assert track.fix['sequence'] == 15
    track.begin_local_reference(2.)
    assert not send(track, frame, mask, 25, 2.5)
    assert track.fix['sequence'] == 15


@pytest.mark.parametrize('category', ['sink', 'board'])
def test_controller_uses_same_tracker_and_category_appropriate_depth_front(config, category):
    policy = DirectFaucetPolicy(config, category)
    try:
        assert type(policy.target) is WorkareaViewTrack
        expected = SurfaceEdgeReference if category == 'sink' else AssociatedSurfaceEdge
        assert type(policy.edge) is expected
        assert type(policy.local_edge.reference_factory()) is expected
        # This is a goal-reset component probe, without simulating an arrival.
        policy.reset_goal_observation('board' if category == 'sink' else 'sink')
        expected = AssociatedSurfaceEdge if category == 'sink' else SurfaceEdgeReference
        assert type(policy.edge) is expected
    finally:
        policy.shutdown()


@pytest.mark.parametrize('allowed', [True, False])
def test_actual_polling_entry_needs_only_plain_faucet_detection(config, allowed):
    track, frame, mask = track_input(config)
    track.view_refresh_allowed_since_s = 1.
    responses = []
    owner = SimpleNamespace(semantic_worker=SimpleNamespace(poll=lambda: responses),
        v3=config['development']['stage2_navigation']['v3'],
        atlas=SimpleNamespace(observe=lambda *a: None, coverage=lambda *a: []),
        epoch=1, category='sink', target=track, bearing_guide=SimpleNamespace(observe=lambda *a: None),
        odometry=track.odometry, semantic_records=[], semantic_last_submission=1.)
    for sequence, stamp in [(10, 1.), (15, 1.5)]:
        frame = SimpleNamespace(rgb=frame.rgb, sequence=sequence, time_s=stamp)
        source = SimpleNamespace(frame=frame, task_epoch=1 if allowed else 0,
            category='sink', anchor=0, odom_pose=(0., 0., 0.))
        responses[:] = [dict(source=source, detections=[dict(mask=mask, score=.99)], relevance_scores={})]
        owner.semantic_last_submission = stamp
        TargetCenteredPolicy.update_semantics(owner, frame, np.zeros(3))
    assert (track.fix is not None) == allowed


def test_original_motion_and_observation_methods_unchanged():
    import rgbd_v4.direct_faucet_policy as new_module
    import rgbd_v4.route_policy as old_module
    def methods(path):
        tree = ast.parse(Path(path).read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        return {n.name: ast.dump(n) for n in cls.body if isinstance(n, ast.FunctionDef)}
    new = methods(new_module.__file__)
    old_text = Path(old_module.__file__).read_text().replace('v23', 'v26')
    old_tree = ast.parse(old_text)
    old_cls = next(n for n in old_tree.body if isinstance(n, ast.ClassDef))
    old = {n.name: ast.dump(n) for n in old_cls.body if isinstance(n, ast.FunctionDef)}
    assert new.keys() == old.keys()
    assert [name for name in new if new[name] != old[name]] == ['_new_edge_reference']


def test_native_factory_selects_direct_faucet_policy():
    import rgbd_v4.direct_faucet_policy as module
    path = Path(module.__file__).parents[1] / 'scripts/run_femto_nav3d_native.py'
    tree = ast.parse(path.read_text())
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.If) and
        ast.unparse(node.test) == "config['development']['stage2_navigation']['revision'] == 'rgbd-v4-target-centered-dev-v26'"]
    assert len(matches) == 1
    body = ast.Module(body=copy.deepcopy(matches[0].body), type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(body), '<native-factory>', 'exec'), namespace)
    assert namespace['FemtoPolicy'] is DirectFaucetPolicy
