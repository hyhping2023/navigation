"""Image bearing owns local steering; odometry only bounds the approach area."""
import math
import hashlib
import json
from dataclasses import dataclass
import numpy as np


def command(live,gap,settings):
    if not live.get('valid') or not live.get('horizontal_complete') or not gap.get('valid') or not gap.get('associated_with_target'):
        return np.zeros(2)
    if not 0<=live.get('source_age_s',math.inf)<=settings['local_source_age_s']:
        return np.zeros(2)
    distance=gap['front_gap_m'];error=live['center_error']
    if not math.isfinite(distance) or distance<settings['minimum_gap_m']:
        return np.zeros(2)
    w=0. if abs(error)<=settings['local_center_deadband'] else float(np.clip(
        1.5*live['centering_yaw_error_rad'],-settings['local_angular_limit_rad_s'],settings['local_angular_limit_rad_s']))
    v=min(settings['local_speed_m_s'],max(0.,.6*(distance-settings['desired_gap_m'])))
    if abs(error)>settings['approach_center_tolerance']:v=0.
    return np.array([v,w])


@dataclass
class ObservedTracePlan:
    records: list
    target_sequence: int
    target_time_s: float
    identifier: str

    @classmethod
    def make(cls,records,sequence,stamp):
        frozen=[dict(r,pose=list(r['pose'])) for r in records]
        digest=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
        return cls(frozen,int(sequence),float(stamp),digest)

    def current(self,slam):
        poses=np.array([slam.source_pose(r['anchor'],r['pose']) for r in self.records])
        previous=getattr(self,'previous_poses',poses)
        shift=float(np.max(np.linalg.norm(poses[:,:2]-previous[:,:2],axis=1),initial=0.))
        diff=poses[:,2]-previous[:,2]
        turn=float(np.max(abs(np.arctan2(np.sin(diff),np.cos(diff))),initial=0.))
        old=getattr(self,'reanchor_diagnostic',dict(maximum_step_m=0.,maximum_step_rad=0.))
        self.reanchor_diagnostic=dict(maximum_step_m=max(old['maximum_step_m'],shift),
            maximum_step_rad=max(old['maximum_step_rad'],turn),source_anchors=[r['anchor'] for r in self.records],
            observed_trace_only=True,selected_again=False)
        self.previous_poses=poses.copy();self.binding_valid=True
        return poses,poses[0].copy()
