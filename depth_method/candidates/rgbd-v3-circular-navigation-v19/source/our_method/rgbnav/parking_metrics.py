"""Post-hoc physical motion metrics; never imported by the policy service."""
import itertools
import numpy as np


def motion_metrics(states, observations):
    states = np.asarray(states)
    delta = np.diff(states[:, 2:4], axis=0)
    q = states[:, 5:9]
    yaw = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]),
                     1-2*(q[:, 2]**2+q[:, 3]**2))
    angle = np.arctan2(np.sin(np.diff(yaw)), np.cos(np.diff(yaw)))
    middle = yaw[:-1]+angle/2
    signed = delta[:, 0]*np.cos(middle)+delta[:, 1]*np.sin(middle)
    times = np.array([o['time_s'] for o in observations])
    velocity = np.array([o['policy_prediction']['command_vw'][0] for o in observations])
    signs = np.where(velocity > .01, 1, np.where(velocity < -.01, -1, 0))
    segments = []
    for sign, group in itertools.groupby(range(len(times)), lambda i: signs[i]):
        indices = list(group)
        start, last = indices[0], indices[-1]
        end = times[min(last+1, len(times)-1)]
        if sign and end-times[start] >= .2-1e-8:
            segments.append(dict(gear=int(sign), start_s=float(times[start]), end_s=float(end)))
    changes = sum(a['gear'] != b['gear'] for a, b in zip(segments, segments[1:]))
    return dict(direction_changes=changes, motion_segments=segments,
        path_length_m=float(np.linalg.norm(delta, axis=1).sum()),
        forward_distance_m=float(np.maximum(signed, 0).sum()),
        reverse_distance_m=float(-np.minimum(signed, 0).sum()),
        net_displacement_m=float(np.linalg.norm(states[-1, 2:4]-states[0, 2:4])),
        heading_travel_rad=float(abs(angle).sum()),
        direction_change_definition='Requested |v| > 0.01 m/s for >= 0.2 s; '
                                    'opposite retained signs, ignoring stopped intervals')
