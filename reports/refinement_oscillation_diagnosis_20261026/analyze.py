"""Read-only analysis of the archived terminal-controller rollouts.

World poses are used here only for post-hoc evaluation. No controller is run,
and no historical result, scoring rule, source snapshot or video is modified.
"""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]
SPECS = [
    ('slam_handoff_mpc_recovery_20261026_v2_run2', 1),
    ('refinement_transfer_20261026_v3_run2', 0),
    ('refinement_transfer_20261026_v3_run2', 1),
    ('refinement_transfer_20261026_v3_run2', 2),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_trial(name, index):
    folder = ROOT/'our_method/outputs'/name
    manifest_path = folder/'manifest.json'
    case = json.loads(manifest_path.read_text())['cases'][index]
    episode = folder/f'eval_{index}'/'restored_mpc'
    obs_path, traj_path = episode/'observations.jsonl', episode/'trajectory.npz'
    rows = [json.loads(line) for line in obs_path.read_text().splitlines()]
    times = np.array([r['time_s'] for r in rows])
    prediction = [r['policy_prediction'] for r in rows]
    requested = np.array([p['command_vw'] for p in prediction])
    states = np.load(traj_path)['states']
    q = states[:, 5:9]
    yaw = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
                     1-2*(q[:, 2]**2+q[:, 3]**2))
    delta = np.diff(states[:, 2:4], axis=0)
    dyaw = np.arctan2(np.sin(np.diff(yaw)), np.cos(np.diff(yaw)))
    mid = yaw[:-1]+dyaw/2
    signed_distance = delta[:, 0]*np.cos(mid)+delta[:, 1]*np.sin(mid)
    goal = case['task']['target']
    angle = goal['goal_yaw']
    rotation = np.array([[np.cos(angle), np.sin(angle)],
                         [-np.sin(angle), np.cos(angle)]])
    station_xy = (states[:, 2:4]-goal['goal_xy'])@rotation.T
    signs = np.where(requested[:, 0] > .01, 1,
                     np.where(requested[:, 0] < -.01, -1, 0))
    segments = []
    for direction, group in itertools.groupby(range(len(times)), lambda i: signs[i]):
        ids = list(group)
        start, last = ids[0], ids[-1]
        end = times[min(last+1, len(times)-1)]
        if direction and end-times[start] >= .2-1e-8:
            segments.append(dict(direction=int(direction), start_s=float(times[start]),
                                 end_s=float(end)))
    switches = sum(a['direction'] != b['direction']
                   for a, b in zip(segments, segments[1:]))
    last_pose = next(p['estimated_station_pose'] for p in reversed(prediction)
                     if p.get('estimated_station_pose') is not None)
    result = dict(case_id=case['id'], mode='restored_mpc',
        duration_sim_s=float(states[-1, 1]), direction_switches=switches,
        actual_forward_m=float(np.maximum(signed_distance, 0).sum()),
        actual_reverse_m=float(-np.minimum(signed_distance, 0).sum()),
        actual_path_m=float(np.linalg.norm(delta, axis=1).sum()),
        net_displacement_m=float(np.linalg.norm(states[-1, 2:4]-states[0, 2:4])),
        initial_truth_station_xy=station_xy[0].tolist(),
        final_truth_station_xy=station_xy[-1].tolist(),
        last_estimated_station_pose=last_pose,
        recovery_attempts=max(p.get('recovery_attempts', 0) for p in prediction),
        first_terminal_s=next((r['time_s'] for r in rows
                               if r['policy_prediction'].get('terminal')), None),
        significant_motion_segments=segments,
        sources_sha256={str(p.relative_to(ROOT)): digest(p)
                        for p in [manifest_path, obs_path, traj_path]})
    return result, states, station_xy, signed_distance, times, requested


def main():
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), constrained_layout=True)
    results = []
    for row, spec in enumerate(SPECS):
        result, states, xy, ds, times, requested = read_trial(*spec)
        results.append(result)
        left, right = axes[row]
        points = xy*100
        edges = np.stack([points[:-1], points[1:]], axis=1)
        left.add_collection(LineCollection(edges,
            colors=np.where(ds >= 0, '#2677ba', '#d55d55'), linewidths=1.8))
        left.add_patch(Circle((0, 0), 3, fill=False, ls='--', lw=1, color='#777'))
        left.scatter(*points[0], marker='s', s=32, c='#343b46', label='Start', zorder=3)
        left.scatter(*points[-1], marker='o', s=38, c='#238553', label='Stop', zorder=3)
        left.scatter(0, 0, marker='+', s=45, c='#343b46', zorder=3)
        left.set(xlim=(-12, 18), ylim=(-3.5, 12), aspect='equal',
                 xlabel='Station X: longitudinal (cm)', ylabel='Station Y: lateral (cm)',
                 title=f"{result['case_id']} | path {result['actual_path_m']*100:.1f} cm; "
                       f"net {result['net_displacement_m']*100:.1f} cm")
        left.grid(alpha=.18)
        if row == 0:
            left.legend(fontsize=8, loc='upper left')
        right.plot(times, requested[:, 0]*100, color='#656b74', lw=.8, label='Requested v')
        right.fill_between(times, requested[:, 0]*100, 0,
                           where=requested[:, 0] >= 0, color='#2677ba', alpha=.6)
        right.fill_between(times, requested[:, 0]*100, 0,
                           where=requested[:, 0] < 0, color='#d55d55', alpha=.6)
        right.axhline(0, color='#444', lw=.7)
        right.set(xlim=(0, 18.2), ylim=(-11, 11), xlabel='Simulation time (s)',
                  ylabel='Requested v (cm/s)',
                  title=f"{result['duration_sim_s']:.1f} s | {result['direction_switches']} direction switches")
        right.grid(alpha=.18)
        lateral = right.twinx()
        lateral.plot(states[:, 1], xy[:, 1]*100, color='#232b35', ls='--', lw=1.5,
                     label='Actual lateral error')
        lateral.set(ylim=(0, 11), ylabel='Actual lateral error (cm)')
        if row == 0:
            lateral.legend(fontsize=8, loc='upper right')
    fig.suptitle('Terminal MPC: repeated direction changes while lateral error decreases\n'
                 'Blue = forward; red = reverse. World pose used only for post-hoc evaluation.',
                 fontsize=13)
    fig.savefig(DEST/'motion_diagnosis.png', dpi=165)
    plt.close(fig)
    output = dict(protocol='Read-only post-hoc analysis; original scores and rollouts unchanged.',
        direction_switch_definition='Requested |v| > 0.01 m/s, each retained segment >= 0.2 s; '
                                    'count opposite signs between retained segments, ignoring zero intervals.',
        path_definition='Sum of actual 120 Hz XY trajectory increments; forward/reverse from '
                        'projection onto mid-interval physical heading.',
        facts=['All four selected restored_mpc executions have zero recovery attempts.',
               'Position error decreases, but commanded direction changes 9 to 11 times.',
               'This is inefficient back-and-forth convergence, not zero-progress standstill.'],
        code_based_inference='The MPC permits forward and reverse seeds and replans every 0.1 s. '
            'Its cost has terminal pose, running pose, quadratic smoothness, effort and obstacle '
            'terms, but no discrete reversal penalty, gear state, committed maneuver or terminal '
            'stability condition. These choices are consistent with the observed repeated reversals; '
            'no ablation establishing a single causal mechanism has been performed.',
        trials=results)
    (DEST/'diagnosis.json').write_text(json.dumps(output, indent=2, ensure_ascii=False)+'\n')
    for r in results:
        print(json.dumps({k: r[k] for k in ['case_id', 'duration_sim_s', 'direction_switches',
              'actual_path_m', 'net_displacement_m', 'recovery_attempts']}))


if __name__ == '__main__':
    main()
