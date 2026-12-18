"""Measured stopped observations before translation along a new heading."""
import numpy as np
from .startup_handoff import wrap


class DirectionalEvidenceHold:
    def __init__(self,settings):
        self.settings=settings;self.reference_pose=None;self.reference_anchor=None
        self.active=False;self.started=None;self.pose=None;self.epoch=None
        self.sources=[];self.first_time=None;self.failure=None;self.last={}

    def needed(self,pose,corrected_reference=None):
        reference=self.reference_pose if corrected_reference is None else corrected_reference
        return reference is None or abs(wrap(pose[2]-reference[2]))>self.settings['heading_change_rad']

    def remember(self,pose,anchor):
        # Detect interrupted heading changes; this is not a clearance proof.
        self.reference_pose=np.asarray(pose,float).copy();self.reference_anchor=anchor

    def begin(self,pose,stamp,epoch):
        if self.active:raise RuntimeError('A directional hold is already active')
        self.active=True;self.started=float(stamp);self.pose=np.asarray(pose,float).copy()
        self.epoch=epoch;self.sources=[];self.first_time=None;self.failure=None

    def observe(self,pose,stamp,sequence,stopped,epoch):
        if not self.active:raise RuntimeError('No active directional observation')
        pose=np.asarray(pose,float);elapsed=float(stamp-self.started)
        if elapsed>=self.settings['maximum_s']:
            self.failure='directional_observation_timeout';self.active=False
        elif (not stopped or epoch!=self.epoch or
                np.linalg.norm(pose[:2]-self.pose[:2])>.02 or abs(wrap(pose[2]-self.pose[2]))>.04):
            self.pose=pose.copy();self.epoch=epoch;self.sources=[];self.first_time=None
        else:
            if self.first_time is None:self.first_time=float(stamp)
            if not self.sources or sequence>self.sources[-1]:self.sources.append(int(sequence))
            if len(self.sources)>=3 and stamp-self.first_time>=self.settings['stationary_span_s']-1e-9:
                self.active=False
        self.last=dict(active=self.active,started_s=self.started,elapsed_s=elapsed,
            stopped_source_sequences=list(self.sources),geometry_epoch=self.epoch,
            stationary_span_s=0. if self.first_time is None else float(stamp-self.first_time),
            complete=not self.active and self.failure is None,failure=self.failure,
            motion_authority=False,free_map_written=False)
        return not self.active
