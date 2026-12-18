import copy
from pathlib import Path
import runpy

import numpy as np
import pytest

from rgbnav.rendering import render_settings, capture_profile
from rgbnav.rollout import validate_manifest
from rgbnav.contracts import load_config


def test_new_render_profile_uses_archived_reconstruction_at_calibrated_size():
    config = load_config(Path(__file__).parents[1] / 'config/method_r16_final.json')
    rendering = render_settings(config)
    assert (rendering['width'], rendering['height'], rendering['rt_subframes']) == (1280, 960, 2)
    source = Path(config['dataset']['batch']) / 'runtime_snapshot/rgb_capture_quality.py'
    archived = runpy.run_path(str(source))
    profile = capture_profile(archived['SPATIAL_CAPTURE_QUALITY'], rendering)
    raw = np.zeros((960, 1280, 4), dtype=np.uint8)
    raw[:, :640, 0] = 255
    raw[:, 640:, 2] = 255
    raw[..., 3] = 255
    image = np.asarray(archived['reconstruct_rgb'](raw, profile))
    assert image.shape == (480, 640, 3)
    assert np.array_equal(image[240, 20], [255, 0, 0])
    assert np.array_equal(image[240, 620], [0, 0, 255])
    assert archived['SPATIAL_CAPTURE_QUALITY']['rgb_render_scale'] == 4
    with pytest.raises(ValueError, match='Expected RGB size'):
        archived['reconstruct_rgb'](np.zeros((1920, 2560, 3), np.uint8), profile)


@pytest.mark.parametrize('settings', [dict(width=1280, height=720), dict(width=1280, height=960, rt_subframes=0), dict(width=True)])
def test_invalid_camera_rendering_is_rejected(settings):
    with pytest.raises(ValueError):
        render_settings({'rendering': settings})


def subset_manifest():
    ids = [f'task_{i:06d}_a00' for i in range(10)]
    return dict(split='test_same_layout', subset=True, purpose='test_subset',
                source_split_cases=24, cases=[dict(id=i) for i in ids],
                case_selection=dict(selected_ids=ids), protocol=dict(max_episode_seconds=120.))


def test_test_subset_requires_explicit_mode_and_cannot_masquerade_as_validation():
    manifest = subset_manifest()
    validate_manifest(manifest, test_subset=True)
    with pytest.raises(ValueError):
        validate_manifest(manifest)
    with pytest.raises(ValueError):
        validate_manifest(manifest, validation=True)


@pytest.mark.parametrize('change', ['wrong_split', 'changed_ids', 'short_duration', 'duplicate_ids', 'full_split'])
def test_test_subset_rejects_inconsistent_scope(change):
    manifest = copy.deepcopy(subset_manifest())
    if change == 'wrong_split':
        manifest['split'] = 'validation_same_layout'
    elif change == 'changed_ids':
        manifest['cases'][0]['id'] = 'another_task'
    elif change == 'short_duration':
        manifest['protocol']['max_episode_seconds'] = 20.
    elif change == 'duplicate_ids':
        manifest['cases'][1]['id'] = manifest['cases'][0]['id']
        manifest['case_selection']['selected_ids'] = [c['id'] for c in manifest['cases']]
    else:
        manifest['subset'] = False
    with pytest.raises(ValueError):
        validate_manifest(manifest, test_subset=True)


def test_development_replay_is_explicit_and_not_a_fresh_test_result():
    manifest = subset_manifest()
    manifest['purpose'] = 'development_replay'
    manifest['protocol']['max_episode_seconds'] = 45.
    manifest['case_selection']['explicit_ids'] = manifest['case_selection']['selected_ids']
    validate_manifest(manifest, development=True)
    with pytest.raises(ValueError):
        validate_manifest(manifest, test_subset=True)
