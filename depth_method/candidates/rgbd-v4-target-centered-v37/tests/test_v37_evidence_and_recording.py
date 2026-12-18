import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from femto_dev.stage2_nav3d import load_nav3d
from femto_dev.synchronous_execution import REMOVED_MODULES
from rgbd_v4.navigation_track import BasinObservationTrack
from rgbd_v4.basin_plane import fit_basin_orientation
from rgbd_v4.navigation_diagnostics import compact_packet, expand_packet, read_decisions
from rgbdnav.contracts import transform
from test_v4_target_centered import setup_track
from test_v4_basin_observation import bootstrap, send


@pytest.fixture
def inputs(monkeypatch):
    for name in REMOVED_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import rgbd_v4.navigation_core as module
    cfg = load_nav3d(Path(module.__file__).parents[1] / 'config/femto_depth_v4_target_centered_v37.json')
    y, z = np.meshgrid(np.linspace(-.4, .4, 41), np.linspace(.5, .8, 21))
    points = np.column_stack((np.ones(y.size), y.ravel(), z.ravel()))
    old, f, mask = setup_track(cfg, points)
    t = BasinObservationTrack(cfg, 'sink', old.adapter, old.odometry)
    bootstrap(t, f, mask)
    model = fit_basin_orientation(t.surface_source['points'], t.op['edge_max_residual_m'], t.p['minimum_depth_points'])
    assert t.commit_checkpoint_reference(model, t.surface_source)
    f.sequence, f.time_s, f.depth_time_s = 40, 4., 4.
    return t, f, mask


def test_current_depth_witness_preserves_old_semantic_and_geometry_sources(inputs):
    t, f, _ = inputs
    r = t.live_with_depth(f, np.zeros(3))
    assert r['valid'] and r['identity_source_sequence'] == 40 and r['identity_age_s'] == 0
    assert r['identity_source_kind'] == 'current_registered_depth_on_original_basin_surface'
    assert r['source_sequence'] == 15 and r['source_time_s'] == 1.5
    assert r['semantic_identity']['source_sequence'] == 15 and t.identity_sequence == 15
    assert not r['current_depth_continuity']['semantic_timestamp_restamped']


@pytest.mark.parametrize('kind', ['background', 'empty', 'stale_depth', 'expired_geometry'])
def test_unavailable_depth_cannot_authorize_identity(inputs, kind):
    t, f, _ = inputs
    if kind in ('background', 'empty'):
        points = np.tile([2., 0., .7], (100, 1)) if kind == 'background' else np.empty((0, 3))
        optical = transform(points, np.linalg.inv(t.extrinsic))
        t.adapter.project = lambda frame: (None, optical, None, None, None, None, None)
    elif kind == 'stale_depth':
        f.depth_time_s = 3.
    else:
        f.time_s = f.depth_time_s = 242.
    assert not t.live_with_depth(f, np.zeros(3))['valid']
    assert t.reference['time_s'] == 1.5


def test_graph_correction_reprojects_reference_and_actual_depth_samples(inputs):
    t, f, _ = inputs
    before = t.center().copy()
    t.odometry.source_pose = lambda *args: np.array([.2, -.1, 0.])
    np.testing.assert_allclose(t.center() - before, [.2, -.1, 0.], atol=1e-12)
    assert t.live_with_depth(f, np.array([.2, -.1, 0.]))['valid']
    assert not t.live_with_depth(f, np.zeros(3))['valid']


def test_current_semantics_do_not_move_the_checkpoint_reference(inputs):
    t, f, mask = inputs
    point = t.center().copy()
    t.view_refresh_allowed_since_s = None
    send(t, f, mask, 20, 2.)
    f.depth_time_s = 2.
    r = t.live_with_depth(f, np.zeros(3))
    assert r['identity_source_kind'] == 'actual_current_same_instance_semantic_RGBD'
    assert r['identity_source_sequence'] == 20 and r['source_sequence'] == 15
    np.testing.assert_array_equal(t.center(), point)


def sample_packet():
    trace = dict(phase='entry', exit_authorized=False, exit_remaining_m=0., transit_path=[[0., 0.], [1., 0.]])
    target = dict(source_sequence=15, source_time_s=1.5, current_depth_continuity=dict(sequence=40, time_s=4.))
    return dict(v3=copy.deepcopy(trace), v4=dict(trace, target_track=target, task_region=copy.deepcopy(target)),
                target_confirmed=False, target_evidence=dict(current_identity_valid=True),
                command_vw=[.03, 0.], all_early_brakes_certified=True)


def test_compact_record_is_lossless_and_keeps_actuator_values():
    packet = sample_packet()
    before = copy.deepcopy(packet)
    record = compact_packet(packet)
    assert packet == before and not record['v3'] and 'task_region' not in record['v4']
    assert expand_packet(json.loads(json.dumps(record))) == packet
    assert record['command_vw'] == packet['command_vw'] and record['target_confirmed'] is False
    assert record['target_evidence']['current_identity_valid']


def test_unequal_diagnostic_fields_are_never_deduplicated():
    packet = sample_packet()
    packet['v3']['phase'] = 'exit'
    packet['v4']['task_region']['source_sequence'] = 22
    record = compact_packet(packet)
    assert record['v3']['phase'] == 'exit' and 'task_region' in record['v4']
    assert expand_packet(record) == packet


def test_reader_accepts_historical_and_compact_records(tmp_path):
    packet = sample_packet()
    path = tmp_path / 'decisions.jsonl'
    path.write_text(json.dumps(packet) + '\n' + json.dumps(compact_packet(packet)) + '\n')
    assert list(read_decisions(path)) == [packet, packet]


def test_unknown_or_conflicting_schema_cannot_silently_reconstruct_data():
    record = compact_packet(sample_packet())
    record['_diagnostic_layout']['schema'] = 'unknown'
    with pytest.raises(ValueError):
        expand_packet(record)
    record = compact_packet(sample_packet())
    record['v3']['phase'] = 'forged'
    with pytest.raises(ValueError):
        expand_packet(record)
