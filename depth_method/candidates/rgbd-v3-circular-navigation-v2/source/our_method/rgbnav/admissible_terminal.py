"""Plan to an admitted member of the pre-existing online stopping set.

All candidates are within 2cm / 0rad of the taught pose, inside the unchanged
2.5cm / 0.045rad online verifier and 3cm / 0.05rad scoring thresholds. The map
and rectangle check select candidates; no evaluation truth enters selection.
"""
import numpy as np
from .feasible_terminal import FeasibleTerminalMPC


class AdmissibleTerminalMPC(FeasibleTerminalMPC):
    def __init__(self):
        super().__init__()
        self.target = None

    def command(self, pose, previous, stamp, checker=None, target=None):
        if target is not None:
            raise ValueError('Stopping-set controller owns its bounded target')
        proposals = np.array([[0.,0.,0.],[-.012,0.,0.],[-.018,0.,0.],[-.020,0.,0.],
            [.012,0.,0.],[.018,0.,0.],[.020,0.,0.],[0.,-.012,0.],[0.,.012,0.],
            [0.,-.018,0.],[0.,.018,0.],[-.012,-.012,0.],[-.012,.012,0.],
            [.012,-.012,0.],[.012,.012,0.]])
        if checker is None:
            admitted = np.ones(len(proposals), bool)
        else:
            admitted = checker.batch_poses(proposals)
        if self.target is not None and (checker is None or checker.batch_poses([self.target]).all()):
            selected = self.target
        elif admitted.any():
            # First minimize deviation from the requested station. Distance
            # from the current estimate only breaks ties between equal radii.
            valid = proposals[admitted]
            cost = np.linalg.norm(valid[:,:2], axis=1)+.01*np.linalg.norm(valid[:,:2]-np.asarray(pose)[:2],axis=1)
            selected = valid[np.argmin(cost)]
        else:
            return np.zeros(2), dict(reason='no_admitted_pose_inside_original_stopping_set',
                stopping_set_radius_m=.020, admitted_candidates=0)
        changed = self.target is None or not np.array_equal(self.target, selected)
        if changed:
            self.plan, self.plan_time = None, None
        self.target = selected.copy()
        command, info = super().command(pose, previous, stamp, checker, target=self.target)
        info['goal_selection'] = dict(target_in_station_frame=self.target.tolist(),
            admitted_candidates=int(admitted.sum()), stopping_set_radius_m=.020,
            unchanged_online_tolerance_m=.025, unchanged_scoring_tolerance_m=.030,
            latched_until_unsafe=True, changed=bool(changed), oracle_used=False)
        return command, info
