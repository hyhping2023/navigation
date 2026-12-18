"""Persistent confirmed landmarks, separate from short-lived visible tracks."""
import numpy as np
from .targets import TargetMemory
from .geometry import masked_points


class LandmarkMemory(TargetMemory):
    def reset(self):
        super().reset()
        self.landmark=None
        self.confirmed_at=None
        self.invalidated_reason=None
        self.rejected_associations=0
        self.last_fused_observation_s=None

    @property
    def center(self):
        return self.landmark.copy() if self.landmark is not None else super().center

    def update(self,detections,geometry,time_s):
        if self.landmark is not None:
            accepted=[]
            for detection in detections:
                points=masked_points(geometry.depth_m,detection["mask"],self.K,
                    geometry.map_from_camera,.15,4.,stride=8)
                if len(points)<20:continue
                center=np.median(points,axis=0)
                if np.linalg.norm(center[:2]-self.landmark[:2])>self.config["landmarks"]["association_gate_m"]:
                    self.rejected_associations+=1
                    continue
                accepted.append(detection)
            detections=accepted
        super().update(detections,geometry,time_s)
        self._promote(time_s)

    def _promote(self,time_s):
        if self.invalidated_reason is not None:return
        stamp=float(self.observations[-1][0]) if self.observations else None
        if stamp is None or stamp==self.last_fused_observation_s:return
        if super().confirmed(time_s):
            recent=[p for t,p in self.observations if time_s-t<=self.config["perception"]["max_age_s"]]
            center=np.median(recent,axis=0)
            if self.landmark is None:
                self.landmark=center.copy();self.confirmed_at=float(time_s)
            elif np.linalg.norm(center[:2]-self.landmark[:2])<=self.config["landmarks"]["association_gate_m"]:
                self.landmark=.8*self.landmark+.2*center
            self.last_fused_observation_s=stamp

    def confirmed(self,time_s):
        self._promote(time_s)
        return bool(self.landmark is not None and self.invalidated_reason is None)

    def invalidate(self,reason):
        self.invalidated_reason=str(reason)

    def diagnostics(self,time_s):
        result=super().diagnostics(time_s)
        result.update(memory_kind="persistent_confirmed_landmark",confirmed_at_s=self.confirmed_at,
            visible_recently=bool(time_s-self.last_seen<self.config["landmarks"]["freshness_s"]),
            invalidated_reason=self.invalidated_reason,rejected_associations=self.rejected_associations,
            last_fused_observation_s=self.last_fused_observation_s)
        return result
