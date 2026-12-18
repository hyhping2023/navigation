"""Measured, bounded rotation; it never sets a target or creates free cells."""
import math
import numpy as np
from rgbdnav.planning import wrap


class NextGoalScan:
    def __init__(self,maximum_s):
        self.maximum_s=maximum_s;self.started_s=None;self.last_yaw=None
        self.swept_rad=0.;self.direction=None;self.source_sequence=None
        self.source_time_s=None;self.completed=False

    def command(self,pose,stamp,category,atlas,slam,speed):
        if self.started_s is None:
            self.started_s=stamp;self.last_yaw=float(pose[2]);self.direction=-1.
            for view in reversed(atlas.views):
                if category not in view['scores'] or not 0<=stamp-view['time_s']<=3.:continue
                scores=view['scores'][category]
                side=0 if scores[0]>scores[2] else 2
                source_pose=slam.source_pose(view['anchor'],view['pose'])
                error=wrap(atlas.directions(source_pose[2])[side]-pose[2])
                self.direction=1. if error>0 else -1.
                self.source_sequence=view['sequence'];self.source_time_s=view['time_s']
                break
        else:
            self.swept_rad=max(0.,self.swept_rad+self.direction*wrap(pose[2]-self.last_yaw))
            self.last_yaw=float(pose[2])
        self.completed=bool(stamp-self.started_s>=self.maximum_s or self.swept_rad>=2*math.pi)
        return np.zeros(2) if self.completed else np.array([0.,self.direction*speed])

    def diagnostics(self):
        return dict(started_s=self.started_s,maximum_s=self.maximum_s,
            swept_measured_rad=self.swept_rad,direction=self.direction,
            direction_source_sequence=self.source_sequence,direction_source_time_s=self.source_time_s,
            completed=self.completed,translation_allowed=False,free_space_authority=False)
