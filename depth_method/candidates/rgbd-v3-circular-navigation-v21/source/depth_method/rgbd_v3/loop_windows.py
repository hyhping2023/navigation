"""One optional normal graph correction per actual stopped handover window.

Matching thresholds and loss recovery remain in the original SLAM frontend.
A map revision never grants another window, so stationary loop matches cannot
starve an already selected navigation action.
"""
import numpy as np


class LoopWindows:
    def __init__(self):
        self.window=0;self.reason='initial_observation';self.spent=None
        self.allowed=False;self.deferred=0;self.events=[]

    def open(self,reason):
        self.window+=1;self.reason=reason

    def allow(self,applied,previous,blocked):
        a=np.asarray(applied,float)
        p=np.asarray(previous,float) if previous is not None else np.array([np.nan,np.nan])
        stopped=(a.shape==(2,) and p.shape==(2,) and np.isfinite([a,p]).all() and
            abs(a[0])<=.005 and abs(p[0])<=.005 and abs(a[1])<=.02 and abs(p[1])<=.02)
        self.allowed=bool(stopped and not blocked and self.spent!=self.window)
        if not self.allowed:self.deferred+=1
        return self.allowed

    def record(self,before,after):
        if after==before:return
        self.spent=self.window
        self.events.append(dict(window=self.window,reason=self.reason,revision=int(after),normal_window=self.allowed))
        self.events=self.events[-64:]

    def diagnostics(self):
        return dict(window=self.window,reason=self.reason,spent_window=self.spent,
            normal_loop_allowed=self.allowed,deferred_frames=self.deferred,events=self.events,
            graph_revision_grants_window=False,tracking_loss_recovery_unchanged=True)
