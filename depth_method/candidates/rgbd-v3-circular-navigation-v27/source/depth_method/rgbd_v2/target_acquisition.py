"""Bounded target observation requests; never a target or motion certificate."""
import math
import numpy as np
from rgbdnav.planning import wrap


def configure(config):
    settings=config['development']['stage2_navigation']['depth_v2'].get('target_acquisition',{})
    if not settings:return config
    if (settings.get('revision')!='rgbd-v2-target-acquisition-v1' or settings.get('enabled') is not True or
            settings.get('mode') not in ('hold','center') or settings.get('categories')!=['board'] or
            settings.get('confirmation_observations') not in (2,3) or
            settings.get('writes_free_map') is not False or settings.get('motion_authority') is not False or
            not .2<=settings.get('semantic_period_s',0)<=.5 or
            not 1<=settings.get('hold_s',0)<=3 or not 2<=settings.get('maximum_s',0)<=6 or
            not 0<settings.get('turn_rate_rad_s',0)<=.2 or not 0<settings.get('maximum_turn_rad',0)<=.35 or
            not 1<=settings.get('maximum_attempts',0)<=3):
        raise ValueError('Explicit bounded acquisition experiment required')
    config['perception']['confirmation_observations']=settings['confirmation_observations']
    return config


class TargetAcquisition:
    def __init__(self,settings):
        self.settings=settings;self.active=None;self.attempts=0;self.consumed=-1
        self.next_attempt_s=-math.inf;self.last={};self.finished_elapsed=0.

    def finish(self,stamp,reason,source_sequence):
        state=self.active
        self.finished_elapsed=0. if state is None else max(0.,stamp-state['started'])
        self.consumed=max(self.consumed,source_sequence)
        self.next_attempt_s=stamp+3.;self.active=None
        self.last=dict(status=reason,attempts=self.attempts,elapsed_s=self.finished_elapsed,
                       target_confirmation_overridden=False,motion_authority=False,writes_free_map=False)

    def begin(self,stamp,pose,source_sequence,anchor_id,goal_yaw):
        self.active=dict(started=stamp,pose=np.asarray(pose).copy(),anchor_id=anchor_id,
                         source_sequence=source_sequence,goal_yaw=goal_yaw,hold_started=None)
        self.attempts+=1

    def command(self,stamp,pose,stopped,reference,confirmed,source_sequence):
        state=self.active
        if state is None:return None
        if confirmed:
            self.finish(stamp,'target_confirmed',source_sequence);return None
        if stamp-state['started']>=self.settings['maximum_s']:
            self.finish(stamp,'bounded_acquisition_timeout',source_sequence);return None
        if np.linalg.norm(np.asarray(pose)[:2]-reference[:2])>.06:
            self.finish(stamp,'acquisition_translation_drift',source_sequence);return None
        command=np.zeros(2);status='acquisition_brake'
        error=wrap(reference[2]+state['goal_yaw']-state['pose'][2]-pose[2])
        if stopped or state.get('turn_started',False):
            if self.settings['mode']=='center' and abs(error)>.04 and state['hold_started'] is None:
                command[1]=float(np.clip(error*1.5,-self.settings['turn_rate_rad_s'],self.settings['turn_rate_rad_s']))
                state['turn_started']=True;status='acquisition_center'
            elif stopped:
                if state['hold_started'] is None:state['hold_started']=stamp
                status='acquisition_stationary_samples'
                if stamp-state['hold_started']>=self.settings['hold_s']:
                    self.finish(stamp,'acquisition_samples_complete_unconfirmed',source_sequence);return None
        self.last=dict(status=status,attempts=self.attempts,started_s=state['started'],source_sequence=state['source_sequence'],
                       yaw_error_rad=float(error),motion_authority=False,writes_free_map=False)
        return command
