"""Read-only counterfactual planning on previously recorded C1 maps."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r16_tools.replay import restore
from rgbnav.contracts import load_config
from rgbnav.evaluation import read_json, sha256, write_json
from rgbnav.motion_lease import leased_motion_safe
from rgbnav.startup_egress import StartupEgressChecker
from rgbnav.startup_observation import StartupObservation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / 'outputs/startup_map_observation_regression_20261027_v2'
    old_config = read_json(source / 'manifest.json')['adapter_config']
    new_config = load_config(ROOT / 'config/method_r16_startup_escape.json')
    records = []
    for episode, stamp in [('episode_001_microwave',3.2),('episode_002_sink',5.8),('episode_003_sink',3.2)]:
        folder = source / 'policy_outputs' / episode
        rows = [json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
        row = next(r for r in rows if r['time_s'] == stamp)
        grid, pose = restore(folder, rows, row, new_config)
        anchor = row['controller_state']['adaptive_startup']['egress_anchor_xy']
        checker = StartupEgressChecker(grid, anchor)
        before = sha256(folder/f'frame_{row["frame"]:06d}.npz')
        arrays = [getattr(grid,key).copy() for key in grid.FIELDS]
        observer = StartupObservation(new_config); observer.initial_rotation_safe=False
        observer.activate(pose, stamp); observer.station_peeks={-1,1}
        began = time.monotonic(); found = observer.select(checker,pose,[0.,0.],.6)
        records.append(dict(episode=episode,time_s=stamp,pose=pose.tolist(),found_action=found,
            decision=observer.decision,wall_seconds=time.monotonic()-began))
        assert all(np.array_equal(a,getattr(grid,k)) for a,k in zip(arrays,grid.FIELDS))
        assert sha256(folder/f'frame_{row["frame"]:06d}.npz')==before
    stops=[]
    for episode in ('episode_001_microwave','episode_002_sink','episode_003_sink'):
        folder=source/'policy_outputs'/episode
        rows=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
        row=next(r for r in rows if r.get('failure')=='practical_braking_blocked')
        previous=row['controller_state']['safety_previous_velocity_vw']
        anchor=row['controller_state']['adaptive_startup']['egress_anchor_xy']
        values=[]
        for cfg in (old_config,new_config):
            grid,pose=restore(folder,rows,row,copy.deepcopy(cfg))
            checker=StartupEgressChecker(grid,anchor)
            values.append(dict(current_body_valid=bool(checker.batch_poses([pose]).all()),
                native_full_brake_valid=bool(leased_motion_safe(checker,pose,previous,[0.,0.]))))
        stops.append(dict(episode=episode,time_s=row['time_s'],previous_velocity_vw=previous,
                          before=values[0],after=values[1]))
    write_json(args.output,dict(mode='Read-only recorded C1 counterfactual; no new physical execution, '
        'no future scans or world pose given to planner. Fresh observer is placed after two peek attempts.',
        source=str(source),decisions=records,stop_certificates=stops,
        map_arrays_unchanged=True,not_a_rollout_success=True))
    print(json.dumps(dict(decisions=[dict(episode=r['episode'],chosen=r['decision']['chosen']) for r in records],stops=stops)))


if __name__=='__main__':main()
