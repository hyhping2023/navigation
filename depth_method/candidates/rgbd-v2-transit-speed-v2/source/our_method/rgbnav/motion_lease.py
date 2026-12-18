"""Receiver-owned command expiry and matching discrete actuator safety model.

The receiver timer must run independently of inference. Isaac uses simulation
time (physics pauses during its synchronous RPC); this is not a real hardware
wall-clock deadline guarantee. Every packet is tied to one reset epoch and its
source observation, so duplicate or late replies cannot extend motion.
"""
import math
import numpy as np
from .actions import CurvatureExecutor


class CommandLease:
    def __init__(self,epoch,maximum_s):
        if not isinstance(epoch,str) or not epoch or not math.isfinite(maximum_s) or maximum_s<=0.:
            raise ValueError('Invalid command lease')
        self.epoch=epoch;self.maximum_s=float(maximum_s)
        self.last_time=self.last_source=self.expires=-math.inf;self.value=np.zeros(2)

    def clock(self,stamp):
        if not math.isfinite(stamp) or stamp<self.last_time-1e-9:
            self.cancel();raise ValueError('Command receiver clock moved backwards')
        self.last_time=max(self.last_time,float(stamp))

    def cancel(self):
        self.value[:]=0.;self.expires=-math.inf

    def offer(self,packet,stamp):
        self.clock(stamp)
        try:
            source=float(packet['observation_time_s']);duration=float(packet['valid_for_s'])
            value=np.asarray(packet['command_vw'],float)
            valid=(packet['epoch']==self.epoch and value.shape==(2,) and np.isfinite(value).all()
                and math.isfinite(source) and 0.<=source<=stamp+1e-9 and source>self.last_source
                and math.isfinite(duration) and 0.<duration<=self.maximum_s+1e-9
                and stamp<source+duration)
        except (KeyError,TypeError,ValueError):valid=False
        if not valid:return False
        self.value=value.copy();self.last_source=source;self.expires=source+duration
        return True

    def command(self,stamp):
        self.clock(stamp)
        return self.value.copy() if stamp<self.expires else np.zeros(2)


class LeasedExecutor:
    def __init__(self,execution,epoch):
        self.motion=CurvatureExecutor(execution)
        self.lease=CommandLease(epoch,execution['command_lease_s'])

    def step(self,requested,time_s,applied,measured_speed,measured_yaw_rate):
        return self.motion.step(self.lease.command(time_s),time_s,applied,measured_speed,measured_yaw_rate)


def discrete_motion_commands(execution,previous,requested,hold_s):
    """30Hz command ramp, bounded hold plus one receiver tick, then full stop."""
    hz=float(execution['control_hz']);delta=np.asarray(execution['max_command_delta_per_control'],float)
    velocity=np.asarray(previous,float).copy();desired=np.asarray(requested,float)
    if (velocity.shape!=(2,) or desired.shape!=(2,) or not np.isfinite(velocity).all()
            or not np.isfinite(desired).all() or not math.isfinite(hold_s) or hold_s<0.):
        raise ValueError('Invalid motion prefix state')
    commands=[]
    for _ in range(max(1,int(math.ceil(hold_s*hz-1e-9)))):
        velocity+=np.clip(desired-velocity,-delta,delta);commands.append(velocity.copy())
    for _ in range(120):
        if np.max(abs(velocity))<1e-9:break
        velocity+=np.clip(-velocity,-delta,delta);commands.append(velocity.copy())
    if np.max(abs(velocity))>=1e-9:raise ValueError('Actuator braking tail did not stop')
    return np.asarray(commands)


def leased_motion_safe(checker,pose,previous,requested):
    from .curvature_map import advance
    settings=checker.grid.config['execution']
    hold=float(settings['command_lease_s'])+1./settings['control_hz']
    sequence=discrete_motion_commands(settings,previous,requested,hold)
    dt=1./settings['control_hz']
    samples={'move':[],'turn':[]}
    def collect(start,commands):
        q=np.asarray(start,float).copy()
        for velocity in commands:
            v,w=velocity
            # Match ArcChecker.motion's same full-rectangle sweep sampling,
            # batching all branches instead of rebuilding SAT arrays per tick.
            n=max(2,int(np.ceil(abs(v)*dt/(checker.grid.resolution*.4)))+1,
                int(np.ceil(abs(w)*dt/.03))+1)
            kind='turn' if abs(v)<1e-8 else 'move'
            samples[kind].extend(advance(q,velocity,t) for t in np.linspace(0.,dt,n))
            q=advance(q,velocity,dt)
        return q
    collect(pose,sequence)
    # A reply can request an earlier stop before expiry. For curved motion,
    # that brake follows a different arc from holding the turn until expiry.
    # Preserve a stopped option at EVERY receiver tick, not only the last one.
    if np.max(abs(np.asarray(requested)))>=1e-9:
        collect(pose,discrete_motion_commands(settings,previous,[0.,0.],0.))
        q=np.asarray(pose,float).copy()
        count=max(1,int(math.ceil(hold*settings['control_hz']-1e-9)))
        for velocity in sequence[:count]:
            q=advance(q,velocity,dt)
            collect(q,discrete_motion_commands(settings,velocity,[0.,0.],0.))
    for kind,values in samples.items():
        if not values:continue
        values=np.unique(np.asarray(values),axis=0)
        for start in range(0,len(values),128):
            if not checker.batch_poses(values[start:start+128],kind=kind).all():
                checker.last_reason='leased_sequence_or_early_braking_sweep_blocked';return False
    if hasattr(checker, 'lease_reserve_safe') and not checker.lease_reserve_safe(pose, previous, requested):
        checker.last_reason='startup_replanning_reserve_blocked';return False
    checker.last_reason='leased_sequence_and_all_early_brakes_checked'
    return True
