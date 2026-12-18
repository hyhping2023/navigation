"""Return to an earlier measured transit pose through the executed approach."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from rgbdnav.planning import wrap
from .transit_clearance import margin, enlarged
from .trajectory import path_clear


class TravelHistory:
    def __init__(self):
        self.records=[]
        self.frozen=None

    def record(self, slam, pose, stamp, sequence, force=False):
        pose=np.asarray(pose,float).copy()
        if self.records and not force:
            old=slam.source_pose(self.records[-1]['anchor'],self.records[-1]['pose'])
            if np.linalg.norm(old[:2]-pose[:2])<.005 and abs(wrap(old[2]-pose[2]))<.02:return
        self.records.append(dict(anchor=int(slam.anchor_id),pose=pose.tolist(),time_s=float(stamp),sequence=int(sequence)))

    def freeze(self,slam,pose,stamp,sequence):
        self.record(slam,pose,stamp,sequence,True)
        self.frozen=[dict(r,pose=list(r['pose'])) for r in self.records]

    def clear(self):
        self.records=[];self.frozen=None


@dataclass
class ReturnPlan:
    entry: object
    records: list
    identifier: str

    @property
    def target_sequence(self):return self.entry.target_sequence
    @property
    def target_time_s(self):return self.entry.target_time_s

    def current(self,slam):
        poses,_=self.entry.current(slam)
        tail=np.array([slam.source_pose(r['anchor'],r['pose']) for r in self.records])
        previous=getattr(self,'previous_return_pose',tail[0])
        shift=float(np.linalg.norm(tail[0,:2]-previous[:2]));turn=abs(float(wrap(tail[0,2]-previous[2])))
        old=getattr(self,'reanchor_diagnostic',dict(maximum_step_m=0.,maximum_step_rad=0.))
        self.reanchor_diagnostic=dict(source_sequence=self.records[0]['sequence'],
            source_anchor=self.records[0]['anchor'],trajectory_id=self.identifier,
            current_pose=tail[0].tolist(),last_step_m=shift,last_step_rad=turn,
            maximum_step_m=max(old['maximum_step_m'],shift),maximum_step_rad=max(old['maximum_step_rad'],turn),
            selected_again=False)
        self.previous_return_pose=tail[0].copy()
        self.binding_valid=bool(np.linalg.norm(tail[-1,:2]-poses[0,:2])<=.012 and abs(wrap(tail[-1,2]-poses[0,2]))<=.025)
        return np.vstack((tail,poses)),tail[0].copy()


def departure_prefix(circle,pose,settings,heading=None):
    length=settings.get('departure_prefix_m',0.)
    if length<=0:return None
    reserved=enlarged(circle,settings['departure_reserve_m'])
    angles=(np.arange(16)*np.pi/8 if heading is None else heading+np.array([0.,-.3,.3,-.6,.6]))
    for angle in angles:
        point=np.asarray(pose[:2])+length*np.array([np.cos(angle),np.sin(angle)])
        if reserved.segment(pose,point):
            return dict(start=np.asarray(pose[:2]).tolist(),end=point.tolist(),length_m=length,
                        heading_rad=float(angle),next_goal_direction_used=heading is not None,
                        execution_authorized=False)
    return None


def select_return(history,entry,slam,circle,checker,settings,departure_heading=None):
    poses,staging=entry.current(slam)
    diagnostic=dict(result='original_staging_fallback',candidate_checks=0,
        desired_circle_extra_m=settings['minimum_circle_extra_m'],entry_length_m=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()),
        wider_return_selected=False,original_staging=staging.tolist())
    if not history.frozen or len(history.frozen)<2:
        diagnostic['reason']='no_executed_transit_tail';return entry,diagnostic
    records=history.frozen
    points=np.array([slam.source_pose(r['anchor'],r['pose']) for r in records])
    if np.linalg.norm(points[-1,:2]-poses[0,:2])>.012 or abs(wrap(points[-1,2]-poses[0,2]))>.025:
        diagnostic['reason']='entry_and_history_anchor_disagree';return entry,diagnostic
    lengths=np.linalg.norm(np.diff(points[:,:2],axis=0),axis=1)
    lookback=np.r_[np.cumsum(lengths[::-1])[::-1],0.]
    fallback=None
    for index in range(len(points)-2,-1,-1):
        if lookback[index]<settings['minimum_lookback_m']:continue
        if lookback[index]>settings['maximum_lookback_m']:break
        if diagnostic['entry_length_m']+lookback[index]>settings['maximum_total_exit_m']+1e-12:break
        if margin(circle,points[index])<settings['minimum_circle_extra_m']:continue
        diagnostic['candidate_checks']+=1
        tail=points[index:]
        if not all(circle.segment(a,b) for a,b in zip(tail[:-1],tail[1:])):continue
        combined=np.vstack((tail,poses))
        if not path_clear(checker,combined,settings['rectangle_tracking_margin_m']):continue
        selected=records[index:]
        digest=hashlib.sha256((entry.identifier+json.dumps(selected,sort_keys=True)).encode()).hexdigest()
        plan=ReturnPlan(entry,selected,digest)
        diagnostic.update(result='earlier_executed_transit_return_selected',wider_return_selected=True,
            return_pose=points[index].tolist(),return_source_sequence=selected[0]['sequence'],
            return_source_time_s=selected[0]['time_s'],lookback_length_m=float(lookback[index]),
            total_exit_length_m=float(diagnostic['entry_length_m']+lookback[index]),
            selected_circle_extra_m=margin(circle,points[index]),executed_tail_points=len(selected),
            rectangle_path_certified=True)
        if settings.get('departure_prefix_m',0.)>0:
            prefix=departure_prefix(circle,points[index],settings,departure_heading)
            diagnostic['departure_prefix']=prefix
            if prefix is None:
                if fallback is None:fallback=(plan,dict(diagnostic))
                continue
        return plan,diagnostic
    if fallback is not None:
        fallback[1]['departure_preference_unavailable']=True
        return fallback
    diagnostic['reason']='no_currently_certified_wider_point_within_bound';return entry,diagnostic
