"""Audit completed startup panoramas using recorded C1 poses and command odometry."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rgbnav.evaluation import read_json, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    folder = parser.parse_args().evaluation.resolve()
    manifest = read_json(folder / 'manifest.json')
    records = []
    for number, case in enumerate(manifest['cases'], 1):
        source = folder / 'policy_outputs' / f'episode_{number:03d}_{case["task"]["target"]["name"]}'
        rows = [json.loads(line) for line in (source / 'predictions.jsonl').read_text().splitlines()]
        end = next((i for i, r in enumerate(rows) if r.get('controller_state', {}).get('task_stage', {}).get('index') == 2), None)
        if end is None:
            records.append(dict(id=case['id'], complete=False))
            continue
        start = next(i for i, r in enumerate(rows[:end]) if r['reason'] in (
            'startup_observation_rotation_site_ready', 'startup_observation_incremental_panorama_ready'))
        station = rows[start:end + 1]
        yaw, xy, digests, odometry, peeks = [], [], [], [], []
        for row in station:
            path = source / f'frame_{row["frame"]:06d}.npz'
            with np.load(path) as data:
                base = data['map_from_base']
                yaw.append(float(np.arctan2(base[1, 0], base[0, 0])))
                xy.append(base[:2, 3].copy())
            digests.append(sha256(path))
            state = row['controller_state']
            odometry.append(state['startup_execution_odometry']['distance_m'])
            peeks.append(state['adaptive_startup']['active_observation']['turn_actions'])
        signed = float(np.unwrap(yaw)[-1] - np.unwrap(yaw)[0])
        bins = np.floor(((np.asarray(yaw) + np.pi) % (2 * np.pi)) / (2 * np.pi) * 12).astype(int)
        assert abs(signed) >= 2 * np.pi - .10, (case['id'], signed)
        assert len(set(bins)) >= 11
        assert np.ptp(odometry) < 1e-7 and len(set(peeks)) == 1
        resumptions = []
        count = 0
        for index, row in enumerate(station):
            now = row['controller_state']['adaptive_startup'].get('panorama_resumptions', 0)
            if now > count:
                shift = float(np.linalg.norm(xy[index] - xy[0]))
                assert shift <= .02 and now == count + 1
                resumptions.append(dict(time_s=row['time_s'], C1_station_shift_m=shift,
                    retained_signed_angle_rad=row['controller_state'].get('survey_signed_travel_rad')))
            count = now
        records.append(dict(id=case['id'], complete=True, station_start_s=station[0]['time_s'],
            handover_s=station[-1]['time_s'], recorded_C1_signed_angle_rad=signed,
            observed_heading_bins=len(set(bins)), receiver_model_translation_m=float(np.ptp(odometry)),
            new_peek_actions=0, stationary_resumptions=resumptions, source_npz_sha256=digests))
    write_json(folder / 'panorama_continuity_validation.json', dict(passed=True, records=records,
        scope='Actual C1 poses only, with unchanged receiver-model translation and no recovery peeks. '
        'No world pose, predicted scan or stitched relocation is credited.'))
    print(json.dumps([{k: v for k, v in r.items() if k != 'source_npz_sha256'} for r in records]))


if __name__ == '__main__':
    main()
