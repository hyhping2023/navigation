"""Keep an intermediate entry pose stable; every edge still needs live checks."""
import numpy as np
from rgbdnav.planning import wrap


def configure(config):
    p=config['development']['stage2_navigation']['depth_v2'].get('entry_goal_commit',{})
    if p and (p.get('enabled') is not True or p.get('revision')!='rgbd-v2-entry-goal-commit-v1' or
              p.get('categories')!=['board'] or p.get('writes_free_map') is not False or p.get('motion_authority') is not False or
              not .05<=p.get('maximum_live_shift_m',0)<=.2 or not .04<=p.get('maximum_live_yaw_rad',0)<=.15 or
              not 5<=p.get('maximum_s',0)<=45):
        raise ValueError('Bounded source-anchored intermediate goal selection required')
    return config


class EntryGoalCommit:
    def __init__(self,settings):
        self.settings=settings;self.reference=None;self.last={};self.commits=0

    def reset(self,reason):
        self.reference=None;self.last=dict(status=reason,active=False,motion_authority=False)

    def choose(self,live,stamp,sequence,anchor,reanchor,entry_distance,occupied):
        live=np.asarray(live,float);reason='new_entry'
        if self.reference is not None:
            r=self.reference;corrected=reanchor(r['anchor'],r['goal'])
            entry=corrected.copy();entry[:2]-=np.array([np.cos(entry[2]),np.sin(entry[2])])*entry_distance
            if stamp-r['started']>self.settings['maximum_s']:reason='entry_commit_expired'
            elif np.linalg.norm(corrected[:2]-live[:2])>self.settings['maximum_live_shift_m']:reason='live_target_moved'
            elif abs(wrap(corrected[2]-live[2]))>self.settings['maximum_live_yaw_rad']:reason='live_target_turned'
            elif occupied(entry):reason='entry_measured_obstacle'
            else:
                self.last=dict(status='same_measured_entry',active=True,source_sequence=r['sequence'],
                    committed_goal_se2=corrected.tolist(),live_docking_goal_se2=live.tolist(),motion_authority=False)
                return corrected.copy()
        self.reference=dict(goal=live.copy(),anchor=anchor,started=stamp,sequence=sequence)
        self.commits+=1;self.last=dict(status=reason,active=True,source_sequence=sequence,commits=self.commits,
            committed_goal_se2=live.tolist(),live_docking_goal_se2=live.tolist(),motion_authority=False)
        return live.copy()
