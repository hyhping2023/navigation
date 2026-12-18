"""Stable target-associated C1 edge orientation; no reference pose inputs."""
from collections import deque
import math
import numpy as np

from .v72_navigator import copy_front
from .waypoint_navigator import wrap


class EdgeAlignment:
    def __init__(self,config):
        self.settings=config.get('edge_alignment',{})
        self.samples=deque(maxlen=12);self.proposal=None;self.locked=None
        self.last_scan=-math.inf;self.revisions=0;self.last_reason='no_stable_edge'

    @property
    def enabled(self):return bool(self.settings.get('enabled'))

    def observe(self,front,target,t,quality,*,allow_revision):
        """Return True only for one sustained material pre-stop correction.

        Repeated processing of one scan cannot confirm an edge. Missing fits
        and small variations neither renew the source timestamp nor unlock a
        selected pose. Existing target-depth range association precedes this.
        """
        if not self.enabled or front is None or not quality or not target.confirmed(t):return False
        s=self.settings;stamp=float(front.get('range_sensor_time_s',-math.inf))
        if (not front.get('geometry_ready') or not 0.<=t-stamp<=.15 or stamp<=self.last_scan
                or not (getattr(target,'object_position_verified',False) or front.get('support_position_verified'))
                or front.get('laser_plane_points',0)<s['minimum_points']
                or front.get('laser_plane_span_m',0.)<s['minimum_span_m']
                or front.get('laser_plane_rmse_m',math.inf)>s['maximum_rmse_m']):return False
        normal=np.asarray(front.get('measured_normal_xy',front['normal_xy']),float)
        center=np.asarray(front.get('measured_center_xy',front['center_xy']),float)
        if normal.shape!=(2,) or center.shape!=(2,) or not np.isfinite(np.r_[normal,center]).all():return False
        if abs(np.linalg.norm(normal)-1.)>.05:return False
        normal=normal/np.linalg.norm(normal);heading=math.atan2(-normal[1],-normal[0])
        self.last_scan=stamp;self.samples.append((stamp,center.copy(),heading,copy_front(front)))
        recent=[q for q in self.samples if 0.<=stamp-q[0]<=s['confirmation_memory_s']]
        if len(recent)<s['confirmation_scans'] or recent[-1][0]-recent[0][0]<s['confirmation_span_s']-1e-8:return False
        angles=np.array([wrap(q[2]-heading) for q in recent]);points=np.array([q[1] for q in recent])
        if (np.max(abs(angles))>s['maximum_normal_spread_rad']
                or np.linalg.norm(points[:,None]-points[None,:],axis=2).max()>s['maximum_center_spread_m']):
            # Start a new coherent group; an old different face cannot vote.
            self.samples=deque([recent[-1]],maxlen=12);return False
        chosen=copy_front(front);heading=wrap(heading+float(np.median(angles)))
        chosen.update(center_xy=np.median(points,axis=0),normal_xy=-np.array([math.cos(heading),math.sin(heading)]),
            heading_rad=heading,edge_alignment_confirmed=True,edge_confirmation_scans=len(recent),
            edge_confirmation_first_source_s=recent[0][0],edge_confirmation_last_source_s=stamp,
            edge_normal_spread_rad=float(np.max(abs(angles))),range_sensor_time_s=stamp)
        self.proposal=chosen
        if self.locked is None:return False
        delta=abs(wrap(chosen['heading_rad']-self.locked['heading_rad']))
        tangent=np.array([-self.locked['normal_xy'][1],self.locked['normal_xy'][0]])
        shift=abs(float((chosen['center_xy']-self.locked['center_xy'])@tangent))
        if (allow_revision and self.revisions<s['maximum_geometry_revisions']
                and recent[-1][0]-recent[0][0]>=s['revision_hold_s']
                and (delta>s['revision_angle_rad'] or shift>s['revision_lateral_m'])):
            self.locked=None;self.revisions+=1;self.last_reason='sustained_material_edge_change';return True
        return False

    def front(self,t):
        if not self.enabled:return None
        front=self.locked if self.locked is not None else self.proposal
        memory=(self.settings['selected_memory_s'] if self.locked is not None
            else self.settings.get('candidate_memory_s',self.settings['confirmation_memory_s']))
        if front is None or not 0.<=t-front['range_sensor_time_s']<=memory:return None
        return copy_front(front)

    def lock(self,front):
        self.locked=copy_front(front);self.last_reason='selected_parking_pose_locked'

    def diagnostics(self,t):
        front=self.front(t)
        return dict(enabled=self.enabled,selected_pose_locked=self.locked is not None,
            geometry_revisions=self.revisions,reason=self.last_reason,
            source_time_s=front['range_sensor_time_s'] if front else None,
            heading_rad=front['heading_rad'] if front else None,
            center_xy=front['center_xy'].tolist() if front else None,
            confirmation_scans=front.get('edge_confirmation_scans',0) if front else 0)
