"""Measured forward-view handover; movement still requires a separate lease."""
import numpy as np


def wrap(angle):return float(np.arctan2(np.sin(angle),np.cos(angle)))


class BoundedStartupScan:
    def __init__(self,settings):
        self.settings=settings;self.anchor=None;self.started=None;self.last_pose=None
        self.phase='initial_hold';self.settled_since=None;self.progress=0.;self.views=0;self.failure=None
        self.departure_offset=None
        self.best_translation_view=None;self.handover_goal_progress=None;self.retargeted_weak_handover=False

    def observe_translation_quality(self,pose,sequence,stamp,stopped,feature_count):
        minimum=self.settings.get('minimum_translation_features',0)
        if not minimum:return True
        if stopped and self.anchor is not None and feature_count>=minimum:
            if self.best_translation_view is None or feature_count>self.best_translation_view['feature_count']:
                progress=self.progress+(0. if self.last_pose is None else wrap(np.asarray(pose)[2]-self.last_pose[2]))
                self.best_translation_view=dict(feature_count=int(feature_count),source_sequence=int(sequence),
                    source_time_s=float(stamp),progress_rad=float(progress))
        good=feature_count>=minimum
        if (not good and stopped and self.phase=='center_hold' and self.best_translation_view is not None and
                self.settings.get('retarget_weak_handover',False) and not self.retargeted_weak_handover):
            self.handover_goal_progress=self.best_translation_view['progress_rad']
            self.retargeted_weak_handover=True;self.phase='return';self.settled_since=None
        return good

    @property
    def baseline_motion_offset(self):
        if self.handover_goal_progress is None:return None
        return wrap(self.handover_goal_progress-(self.departure_offset or 0.))

    @property
    def allow_handover(self):return self.phase=='center_hold'

    def step(self,pose,stamp,stopped,target_ready,departure_bearing=None):
        pose=np.asarray(pose,float)
        if self.anchor is None:self.anchor=pose.copy();self.started=stamp
        if self.last_pose is not None:self.progress+=wrap(pose[2]-self.last_pose[2])
        self.last_pose=pose.copy()
        if np.linalg.norm(pose[:2]-self.anchor[:2])>self.settings['maximum_center_drift_m']:
            self.failure='bounded_startup_center_drift'
        if stamp-self.started>=30.:self.failure='bounded_startup_timeout'
        if self.failure:return np.zeros(2),self.failure
        if target_ready and departure_bearing is not None and self.departure_offset is None:
            self.departure_offset=wrap(departure_bearing-self.anchor[2])
            self.phase='left';self.settled_since=None
        if self.phase in ('initial_hold','left_hold','right_hold','center_hold'):
            if not stopped:self.settled_since=None;return np.zeros(2),'bounded_startup_settle'
            if self.settled_since is None:self.settled_since=stamp
            seconds=self.settings.get('scan_end_hold_s',1.) if self.phase in ('left_hold','right_hold') else .2
            if stamp-self.settled_since<seconds-1e-9:return np.zeros(2),'bounded_startup_observe'
            self.views+=1;self.settled_since=None
            if self.phase=='center_hold':return np.zeros(2),'bounded_startup_forward_handover_ready'
            self.phase='left' if self.phase=='initial_hold' else 'right' if self.phase=='left_hold' else 'return'
        center=0. if self.departure_offset is None else self.departure_offset
        half=self.settings.get('departure_half_scan_rad',.8)
        goal=((self.settings['scan_angle_rad'] if self.departure_offset is None else center-half)
              if self.phase=='left' else center+half if self.phase=='right' else
              center+self.settings.get('handover_heading_offset_rad',0.) if self.handover_goal_progress is None else
              self.handover_goal_progress)
        error=goal-self.progress
        if abs(error)<=.025:
            self.phase='left_hold' if self.phase=='left' else 'right_hold' if self.phase=='right' else 'center_hold'
            self.settled_since=None
            return np.zeros(2),'bounded_startup_endpoint_brake'
        return np.array([0.,float(np.clip(1.5*error,-.6,.6))]),'bounded_startup_'+self.phase


class ForwardViewHandoff:
    def __init__(self, settings):
        self.settings = settings
        self.epoch = None
        self.samples = []
        self.anchor = None
        self.last = {}

    def observe(self, sequence, stamp, pose, stopped, coverage, epoch, geometry_epoch):
        pose = np.asarray(pose, float)
        if epoch != self.epoch:
            self.epoch = epoch
            self.samples = []
            self.anchor = pose.copy()
        if self.anchor is None:
            self.anchor = pose.copy()
        good = bool(stopped and np.isfinite(pose).all() and
                    np.linalg.norm(pose[:2] - self.anchor[:2]) <= self.settings['maximum_center_drift_m'] and
                    coverage >= self.settings['minimum_observed_azimuth_fraction'])
        if self.samples and (geometry_epoch != self.samples[-1][2] or
                             stamp - self.samples[-1][1] > self.settings['maximum_observation_gap_s']):
            self.samples = []
        if not good:
            self.samples = []
        elif not self.samples or sequence > self.samples[-1][0]:
            self.samples.append((int(sequence), float(stamp), int(geometry_epoch)))
            self.samples = self.samples[-self.settings['minimum_observations']:]
        span = 0. if not self.samples else self.samples[-1][1] - self.samples[0][1]
        ready = bool(good and len(self.samples) >= self.settings['minimum_observations'] and
                     span >= self.settings['minimum_stationary_span_s'] - 1e-9)
        self.last = dict(ready=ready, observed_azimuth_fraction=float(coverage),
                         stationary_sources=[s[0] for s in self.samples], stationary_span_s=span,
                         full_panorama_completed=False, motion_authority=False,
                         handover_contract='measured_forward_view_only_full_motion_certification_required')
        return ready
