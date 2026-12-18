"""One measured, budgeted look after a commanded object-category handover."""
import math
import numpy as np
from rgbdnav.planning import wrap
from femto_dev.stage2_slam import compose,inverse


class HandoverSurvey:
    def __init__(self,settings):
        self.settings=settings;self.started=None;self.previous=None;self.source_pose=None
        self.anchor_id=None;self.angle=None;self.hold=[];self.done=False;self.last={}

    def step(self,policy,frame,pose,stopped):
        if self.done:return None
        p=self.settings;now=frame.time_s
        if self.started is None:
            remaining=policy.settings['views']['total_budget_s']-policy.view_total_s
            if (policy.view_count>=policy.settings['views']['maximum_views'] or remaining<p['maximum_s']):
                self.done=True;self.last=dict(status='observation_budget_unavailable',motion_authority=False,writes_free_map=False)
                return None
            if not stopped:
                policy.status='depth_v2_handover_brake_before_look';return np.zeros(2)
            if policy.target.complete_anchor and policy.target.confirmed(now):
                self.done=True;self.last=dict(status='target_already_confirmed',motion_authority=False,writes_free_map=False)
                return None
            for angle in p['angles_rad']:
                command=np.array([0.,math.copysign(p['rate_rad_s'],angle)])
                if (policy.checker.motion(pose,command,abs(angle)/p['rate_rad_s']) and
                        policy._gate(pose,command)):
                    self.angle=angle;break
            if self.angle is None:
                self.done=True;self.last=dict(status='no_certified_quarter_look',motion_authority=False,writes_free_map=False)
                return None
            self.started=now;self.previous=now;self.source_pose=np.asarray(pose).copy()
            self.anchor_id=policy.odometry.anchor_id;policy.view_count+=1;policy.route=None
            self.last=dict(status='quarter_look_selected',start_time_s=now,start_sequence=frame.sequence,
                source_anchor_id=self.anchor_id,source_pose_se2=self.source_pose.tolist(),angle_rad=self.angle,
                initial_full_sweep_map_revision=policy.grid.revision,maximum_s=p['maximum_s'],
                motion_authority=False,writes_free_map=False)
        policy.view_total_s+=max(0.,now-self.previous);self.previous=now
        if policy.target.complete_anchor and policy.target.confirmed(now):
            self.done=True;self.last.update(status='current_target_confirmed',end_time_s=now)
            policy.status='depth_v2_handover_target_confirmed_stop';return np.zeros(2)
        if now-self.started>=p['maximum_s']:
            self.done=True;self.last.update(status='bounded_look_timeout',end_time_s=now)
            policy.status='depth_v2_handover_look_complete_stop';return np.zeros(2)
        corrected=policy.odometry.source_pose(self.anchor_id,self.source_pose)
        delta=compose(corrected,inverse(self.source_pose))
        yaw=wrap(self.source_pose[2]+self.angle+delta[2]);error=wrap(yaw-pose[2])
        self.last.update(current_goal_yaw_rad=float(yaw),elapsed_s=now-self.started,
            charged_observation_s=policy.view_total_s,current_map_revision=policy.grid.revision)
        if abs(error)>.025:
            command=np.array([0.,float(np.clip(1.5*error,-p['rate_rad_s'],p['rate_rad_s']))])
            if policy._gate(pose,command):
                self.last['status']='turning';policy.status='depth_v2_handover_certified_quarter_look';return command
            self.done=True;self.last.update(status='current_motion_gate_blocked',end_time_s=now)
            policy.status='depth_v2_handover_look_blocked_stop';return np.zeros(2)
        if stopped:
            if not self.hold or frame.sequence!=self.hold[-1][0]:self.hold.append((frame.sequence,now))
            policy.last_detection_s=-math.inf
            if len(self.hold)>=p['minimum_frames'] and now-self.hold[0][1]>=p['hold_s']:
                self.done=True;self.last.update(status='one_look_complete',end_time_s=now)
        else:self.hold=[]
        policy.status='depth_v2_handover_fresh_observation_hold';return np.zeros(2)
