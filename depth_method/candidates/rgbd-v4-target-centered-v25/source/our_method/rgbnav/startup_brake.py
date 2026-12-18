"""Use an unexpired, already checked early-stop branch across small C1 corrections.

Only a zero command is permitted. New motion always needs the new map's full
certificate. A current obstacle/risk veto, stale scan, large pose correction,
wrong actuator state or source expiry cancels this stopped reobservation path.
"""
import math
import numpy as np

from .curvature_map import ArcChecker, advance
from .motion_lease import leased_motion_safe
from .waypoint_navigator import wrap


class StartupBrake:
    def __init__(self,config):
        self.config=config;self.packet=None;self.brake_at=None;self.count=0;self.info={}

    def remember(self,pose,previous,command,t):
        self.packet=dict(pose=np.asarray(pose,float).copy(),previous=np.asarray(previous,float).copy(),
                         command=np.asarray(command,float).copy(),time=float(t))
        self.brake_at=None

    def allows(self,grid,pose,previous,t,scan_time,scan_valid):
        settings=self.config.get('startup_active_observation',{})
        if not settings.get('retain_certified_brake') or self.packet is None:return False
        packet=self.packet;execution=self.config['execution'];age=t-packet['time'];dt=1./execution['control_hz']
        if not (scan_valid and 0.<=t-scan_time<=.15 and 0.<age<=.8):return False
        if self.brake_at is None:
            if age>execution['command_lease_s']+1e-9 or self.count>=3:return False
            braking=t
        else:braking=self.brake_at
        ticks=int(round(age/dt))
        if abs(ticks*dt-age)>1e-6:return False
        q=packet['pose'].copy();velocity=packet['previous'].copy()
        delta=np.asarray(execution['max_command_delta_per_control'])
        for tick in range(ticks):
            stamp=packet['time']+tick*dt
            desired=packet['command'] if stamp<braking-1e-9 else np.zeros(2)
            velocity+=np.clip(desired-velocity,-delta,delta);q=advance(q,velocity,dt)
        xy_error=float(np.linalg.norm(q[:2]-pose[:2]));yaw_error=abs(wrap(q[2]-pose[2]))
        if xy_error>.01 or yaw_error>.035 or not np.allclose(velocity,previous,atol=1e-6,rtol=0.):return False
        # Ordinary occupied/RGB/near-risk padding stays at the original margin.
        # Unknown-only disagreement with the previous source frame cannot
        # authorize any nonzero command or a new unobserved trajectory.
        if not leased_motion_safe(ArcChecker(grid),pose,previous,[0.,0.]):return False
        if self.brake_at is None:self.brake_at=t;self.count+=1
        self.info=dict(source_time_s=packet['time'],stop_requested_at_s=self.brake_at,
            source_age_s=age,position_correction_m=xy_error,heading_correction_rad=yaw_error,
            source_all_early_brakes_previously_checked=True,current_obstacle_risk_brake_checked=True,
            zero_command_only=True,ordinary_margin_unchanged=True,count=self.count)
        return True
