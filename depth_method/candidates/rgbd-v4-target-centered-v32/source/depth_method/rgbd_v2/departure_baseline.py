"""Cold-start observation inside the fixed certificate, using forward motion."""
import math
import numpy as np
from .startup_handoff import wrap


class DepartureBaseline:
    def __init__(self,settings):
        self.settings=settings;self.started=None;self.mode='turn_away';self.offset=None
        self.view_index=0;self.hold_started=None;self.sources=[];self.done=False;self.failure=None
        self.last={};self.accounted=False;self.views=[]
        self.motion_offset=None

    def step(self,pose,anchor,stamp,sequence,stopped,departure_offset,whole_body_in_fixed_certificate=False,motion_heading_offset=None):
        pose=np.asarray(pose,float);anchor=np.asarray(anchor,float)
        if self.started is None:self.started=float(stamp);self.offset=float(departure_offset)
        if self.motion_offset is None:self.motion_offset=float(np.pi if motion_heading_offset is None else motion_heading_offset)
        elapsed=stamp-self.started;direction=anchor[2]+self.offset
        forward=np.array([math.cos(direction),math.sin(direction)])
        travel=np.array([math.cos(direction+self.motion_offset),math.sin(direction+self.motion_offset)])
        relative=pose[:2]-anchor[:2];progress=float(relative@travel)
        lateral=float(relative@np.array([-travel[1],travel[0]]))
        outside_center=np.linalg.norm(relative)>self.settings['maximum_center_radius_m']
        geometric_refinement=(self.settings.get('center_guard_mode')=='refine_full_body_certificate' and
                              whole_body_in_fixed_certificate)
        if not self.done and outside_center and not geometric_refinement:
            self.failure='initial_baseline_center_bound_exceeded'
        if not self.done and elapsed>=self.settings['maximum_s']:self.failure='initial_baseline_observation_budget_exhausted'
        def result(command,status):
            self.last=dict(mode=self.mode,elapsed_s=float(elapsed),forward_motion_only=True,
                initial_certificate_rolls=False,progress_away_m=float(-relative@forward),lateral_m=lateral,
                measured_translation_progress_m=progress,motion_heading_offset_rad=self.motion_offset,
                observed_sources=list(self.sources),done=self.done,failure=self.failure,
                departure_offset_rad=self.offset,view_index=self.view_index,completed_views=list(self.views),
                center_bound_refined_with_full_body=bool(outside_center and geometric_refinement),
                lateral_guard_refined_with_full_body=bool(abs(lateral)>.015 and geometric_refinement))
            return np.asarray(command,float),status
        if self.failure:return result([0,0],self.failure)
        if self.done:return result([0,0],'initial_baseline_complete')
        if self.mode=='advance':
            if abs(lateral)>.015 and not geometric_refinement:
                self.failure='initial_baseline_lateral_drift';return result([0,0],self.failure)
            if progress>=self.settings['distance_m']-.005:
                self.mode='turn_view';return result([0,0],'initial_baseline_translation_brake')
            target=anchor[:2]+self.settings['distance_m']*travel;delta=target-pose[:2]
            error=wrap(math.atan2(delta[1],delta[0])-pose[2])
            speed=0. if abs(error)>.15 else .05 if self.settings['distance_m']-progress>.015 else .03
            return result([speed,np.clip(4*error,-.4,.4)],'initial_baseline_forward_translation')
        target=direction+self.motion_offset if self.mode=='turn_away' else direction+self.settings['view_offsets_rad'][self.view_index]
        error=wrap(target-pose[2])
        if self.mode=='hold_view':
            if not stopped or abs(error)>.07:
                self.hold_started=None;self.sources=[]
                if abs(error)>.07:self.mode='turn_view'
                return result([0,0],'initial_baseline_settle')
            if self.hold_started is None:self.hold_started=stamp
            if not self.sources or sequence>self.sources[-1]:self.sources.append(int(sequence))
            if stamp-self.hold_started>=self.settings['hold_s']-1e-9 and len(self.sources)>=3:
                self.views.append(dict(offset_rad=self.settings['view_offsets_rad'][self.view_index],
                    sources=list(self.sources),held_s=float(stamp-self.hold_started),pose_se2=pose.tolist(),
                    source_time_s=float(stamp)))
                self.view_index+=1;self.hold_started=None;self.sources=[]
                if self.view_index==len(self.settings['view_offsets_rad']):self.done=True;self.mode='complete'
                else:self.mode='turn_view'
            return result([0,0],'initial_baseline_complete' if self.done else 'initial_baseline_measured_hold')
        if abs(error)>.05:
            return result([0,np.clip(4*error,-.4,.4)],'initial_baseline_'+self.mode)
        if not stopped:return result([0,0],'initial_baseline_heading_brake')
        if self.mode=='turn_away':self.mode='advance'
        else:self.mode='hold_view';self.hold_started=None;self.sources=[]
        return result([0,0],'initial_baseline_heading_settled')
