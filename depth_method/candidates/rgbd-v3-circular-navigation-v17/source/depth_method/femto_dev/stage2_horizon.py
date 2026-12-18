"""Qualify original depth sources through every native hold/braking branch."""
import math
import numpy as np
from rgbnav.motion_lease import leased_motion_safe,discrete_motion_commands


def lease_horizon(execution,previous,requested):
    dt=1./execution['control_hz'];hold=execution['command_lease_s']+dt
    sequence=discrete_motion_commands(execution,previous,requested,hold)
    def budget(commands):
        return float((abs(commands[:,0])*.01+abs(commands[:,1])*.001).sum()*dt)
    bound_time=len(sequence)*dt;bound_budget=budget(sequence)
    count=max(1,int(math.ceil(hold*execution['control_hz']-1e-9)))
    for k in range(count+1):
        velocity=np.asarray(previous) if k==0 else sequence[k-1]
        tail=discrete_motion_commands(execution,velocity,[0.,0.],0.)
        bound_time=max(bound_time,(k+len(tail))*dt)
        bound_budget=max(bound_budget,budget(sequence[:k])+budget(tail))
    return bound_time,bound_budget


class HorizonChecker:
    def __init__(self,checker,time_s,budget_m):
        self.checker=checker;self.grid=checker.grid;self.time_s=time_s;self.budget_m=budget_m
        self.last_reason='not_checked'

    def batch_poses(self,poses,**kwargs):
        results=[];rejected=None
        for q in poses:
            report=self.checker.assess(q,evaluation_time_s=self.time_s,evaluation_budget_m=self.budget_m)
            results.append(report['valid'])
            if rejected is None and not report['valid']:rejected=report
        if rejected is not None:
            self.checker.last_report=rejected;self.checker.last_reason=rejected['reason']
        return np.asarray(results,bool)


def horizon_leased_motion_safe(checker,pose,previous,requested):
    time_s,budget=lease_horizon(checker.grid.config['execution'],previous,requested)
    wrapped=HorizonChecker(checker,checker.grid.time+time_s,checker.grid.pose_budget+budget)
    valid=leased_motion_safe(wrapped,pose,previous,requested)
    checker.last_reason=wrapped.last_reason
    return valid
