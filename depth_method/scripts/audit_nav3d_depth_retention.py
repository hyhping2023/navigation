"""Audit retained depth provenance against the unchanged original input stream.

This reads completed experiments; it does not replay a policy or grant motion.
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round', type=Path, required=True)
    folder = parser.parse_args().round.resolve()
    output = folder/'measured_depth_retention_dataflow.json'
    if output.exists():
        raise FileExistsError(output)
    experiment = read(folder/'experiment.json')
    for name in experiment['cases']:
        while not (folder/'native'/name/'result.json').exists():
            time.sleep(5)
    errors, cases = [], []
    for name in experiment['cases']:
        case = folder/'native'/name
        config = read(case/'derived_config.json')
        e = config['development']['stage2_navigation']['evidence']
        expected_settings = dict(source_interval_s=.1, maximum_sources=1201,
            minimum_structure_observations=2, structure_max_age_s=120.,
            relative_pose_budget_m=.025, obstacle_clear_observations=4,
            independent_clear_interval_s=.2)
        for key, value in expected_settings.items():
            if e[key] != value:
                errors.append([name, 'changed_evidence_requirement', key])
        decisions = [json.loads(line) for line in (case/'decisions.jsonl').read_text().splitlines()]
        expected, peak_count, peak_bytes = [], 0, 0
        for index, decision in enumerate(decisions):
            if decision['tracking']['tracked']:
                stamp = decision['observation_time_s']
                if not expected or stamp-expected[-1][1] >= e['source_interval_s']-1e-8:
                    expected.append((index, stamp))
                expected = [(seq, t) for seq, t in expected if stamp-t <= e['structure_max_age_s']]
                expected = expected[-e['maximum_sources']:]
            stats = decision.get('map', {})
            count = stats.get('retained_depth_sources')
            if count is not None and count != len(expected):
                errors.append([name, index, 'source_count_differs_from_actual_tracked_input', count, len(expected)])
            retained_bytes = stats.get('retained_depth_storage_bytes', 0)
            peak_count, peak_bytes = max(peak_count, count or 0), max(peak_bytes, retained_bytes)
            if stats.get('start_prior_in_map', False) or decision.get('start_prior_written_to_map', False):
                errors.append([name, index, 'prior_written_into_measured_map'])
        # Read each compressed array once; repeated NPZ access would repeatedly
        # decompress the entire retained depth archive.
        source_path = case/'saved_session/measured_sources.npz'
        with np.load(source_path, allow_pickle=False) as saved:
            sequences = saved['sequences']
            stamps = saved['times']
            poses = saved['odom_poses']
            depths = saved['depths']
        if sequences.tolist() != [seq for seq, _ in expected]:
            errors.append([name, 'saved_sequences_differ_from_qualified_original_input'])
        if not np.array_equal(stamps, np.asarray([t for _, t in expected])):
            errors.append([name, 'saved_source_times_changed'])
        h, w = config['development']['depth']['height'], config['development']['depth']['width']
        yy, xx = np.mgrid[:h, :w]
        circle = (xx+.5-w/2)**2+(yy+.5-h/2)**2 <= (w/2)**2
        frozen = case/'source_snapshot'
        template = np.load(frozen/'depth_method'/config['development']['self_depth_template'])
        matching = 0
        for i, sequence in enumerate(sequences):
            sequence = int(sequence)
            if not 0 <= sequence < len(decisions):
                errors.append([name, 'invalid_source_sequence', sequence])
                continue
            decision = decisions[sequence]
            raw = np.load(case/'depth_f32'/f'{sequence:06d}.npy')
            raw[~circle] = np.nan
            own = np.isfinite(template) & np.isfinite(raw) & (
                np.abs(raw-template) <= config['development']['self_depth_match_tolerance_m'])
            raw[own] = np.nan
            if not np.array_equal(depths[i], raw, equal_nan=True):
                errors.append([name, sequence, 'depth_not_identical_to_masked_original_input'])
            else:
                matching += 1
            if not decision['tracking']['tracked']:
                errors.append([name, sequence, 'unlocalized_frame_retained'])
            if not np.array_equal(poses[i], np.asarray(decision['estimated_pose_se2'])):
                errors.append([name, sequence, 'saved_source_pose_changed'])
        maximum_bytes = e['maximum_sources']*h*w*np.dtype(np.float32).itemsize
        if peak_bytes > maximum_bytes or depths.nbytes > maximum_bytes:
            errors.append([name, 'retained_raw_array_bound_exceeded'])
        first_count = next((d['map']['retained_depth_sources'] for d in decisions
            if 'retained_depth_sources' in d.get('map', {})), None)
        if first_count != 1:
            errors.append([name, 'cold_start_has_preloaded_depth_sources', first_count])
        cases.append(dict(case=name, input_frames=len(decisions),
            actual_tracked_input_frames=sum(d['tracking']['tracked'] for d in decisions),
            final_retained_sources=len(sequences), original_depth_frames_equal_after_original_mask=matching,
            peak_retained_sources=peak_count, peak_retained_raw_bytes=peak_bytes,
            maximum_retained_raw_bytes=maximum_bytes, evidence_settings=expected_settings,
            first_retained_source_count=first_count, saved_sources_sha256=digest(source_path),
            decisions_sha256=digest(case/'decisions.jsonl')))
        del depths
    snap = folder/'final_analysis_source'
    snap.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), snap/Path(__file__).name)
    result = dict(scope='original_input_depth_retention_provenance_not_navigation_acceptance',
        passed=not errors, errors=errors, cases=cases,
        new_native_executions=0, additional_sensor_or_capture=False,
        old_or_future_diagnostic_map_loaded=False,
        full_body_safety_proof='separate_frozen_causal_lease_and_all_early_braking_replay',
        audit_source_sha256=digest(Path(__file__)))
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
