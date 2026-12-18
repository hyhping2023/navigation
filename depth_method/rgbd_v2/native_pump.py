"""Engine-thread actuator writes independent of cooperative capture awaits.

This is not an OS real-time thread. Blocking the engine/event-loop thread still
blocks writes; the measured capability and timing gate must report that fact.
"""
import asyncio
import threading
import time
import numpy as np


class PhysicsStepClock:
    """Measured physics-step time, including any unowned engine advances."""
    def __init__(self,subscribe,scene_id=None,require_lockstep=False):
        self.seconds=0.;self.steps=0;self.invalid=False;self.minimum_dt=None;self.maximum_dt=None
        self.contexts=[]
        self.scene_id=scene_id;self.require_lockstep=require_lockstep;self.by_scene_seconds={}
        self.subscription=subscribe(on_update=self._step,pre_step=False,order=0)

    def _step(self,dt,context):
        dt=float(dt)
        if not np.isfinite(dt) or dt<0:self.invalid=True;return
        scene=None if context is None else int(context.scene_path)
        self.by_scene_seconds[scene]=self.by_scene_seconds.get(scene,0.)+dt
        if self.scene_id is not None and scene!=self.scene_id:return
        self.seconds+=dt;self.steps+=1
        if len(self.contexts)<8:self.contexts.append(repr(context))
        self.minimum_dt=dt if self.minimum_dt is None else min(self.minimum_dt,dt)
        self.maximum_dt=dt if self.maximum_dt is None else max(self.maximum_dt,dt)

    def __call__(self):
        if self.invalid:raise RuntimeError('Invalid measured physics-step duration')
        if self.require_lockstep and self.by_scene_seconds:
            if self.scene_id not in self.by_scene_seconds or any(abs(v-self.seconds)>1e-5 for v in self.by_scene_seconds.values()):
                raise RuntimeError('Physics scenes are not advancing in lockstep')
        return self.seconds

    def close(self):self.subscription=None


def physx_step_clock(interface):
    # Generic core callbacks can include other registered backends. The robot
    # is a PhysX articulation, so its execution clock uses PhysX post steps.
    def subscribe(*,on_update,pre_step,order):
        return interface.subscribe_physics_step_events(lambda dt:on_update(dt,None))
    return PhysicsStepClock(subscribe)


def scene_step_clock(interface,scene_id):
    return PhysicsStepClock(interface.subscribe_physics_on_step_events,scene_id=int(scene_id),require_lockstep=True)


class BackendStepClock:
    """Use the selected engine backend's counter, not ambiguous callbacks."""
    def __init__(self,interface,simulation_id,scene_id,get_step_s):
        self.interface=interface;self.simulation_id=simulation_id;self.scene_id=scene_id
        self.get_step_s=get_step_s
        self.initial=int(interface.get_simulation_step_count(simulation_id));self.steps=0
        self.minimum_dt=self.maximum_dt=1/120
    def __call__(self):
        # The manager passes this exact dt to simulate(). Backend rate queries
        # describe configured scene settings, not that explicit manual interval.
        dt=float(self.get_step_s())
        if not np.isfinite(dt) or abs(dt-1/120)>1e-12:raise RuntimeError('Original 120Hz backend timestep changed')
        self.steps=int(self.interface.get_simulation_step_count(self.simulation_id))-self.initial
        if self.steps<0:raise RuntimeError('Physics backend counter reset')
        return self.steps*dt
    @property
    def seconds(self):return self()
    def close(self):pass


def backend_step_clock(registry,interface,scene_id,get_step_s):
    active=[identifier for identifier in registry.get_simulation_ids()
            if registry.is_simulation_active(identifier) and 'physx' in registry.get_simulation_name(identifier).lower()]
    if len(active)!=1:raise RuntimeError('Exactly one active PhysX backend required')
    return BackendStepClock(interface,active[0],scene_id,get_step_s)


class NativeActuationPump:
    def __init__(self,control,state,write_wheels,step,*,observe=None,before_tick=None,hz=30.,max_rows=8192,clock=time.perf_counter,sim_clock=None):
        self.control=control;self.state=state;self.write_wheels=write_wheels;self.step=step
        self.observe=observe;self.hz=float(hz);self.max_rows=max_rows;self.clock=clock
        self.before_tick=before_tick
        self.owner_thread=threading.get_ident();self.rows=[];self.steps=0;self.task=None
        self.running=False;self.error=None;self.last_write=None;self.zero_write_confirmed=False
        self.sim_clock=sim_clock;self.sim_origin=None if sim_clock is None else float(sim_clock())

    @property
    def sim_time_s(self):return self.steps/self.hz

    def _write(self,command):
        if threading.get_ident()!=self.owner_thread:raise RuntimeError('Native actuator called outside engine thread')
        before=self.clock();self.write_wheels(self.control.wheel_rates(command));after=self.clock()
        self.zero_write_confirmed=bool(not np.asarray(command).any())
        self.last_write=after
        return before,after

    def tick(self):
        if threading.get_ident()!=self.owner_thread:raise RuntimeError('Native actuator called outside engine thread')
        if len(self.rows)>=self.max_rows:raise RuntimeError('Bounded native control record capacity exhausted')
        entered=self.clock()
        if self.sim_clock is not None and abs(self.sim_clock()-self.sim_origin-self.sim_time_s)>1e-5:
            raise RuntimeError('Physics advanced outside the owning native pump')
        if self.last_write is not None and entered-self.last_write>.12:
            # Recovery requires a new captured source, not a renewed heartbeat.
            self.control.stop()
        if self.before_tick is not None:self.before_tick(self.control)
        state=self.state();speed=float(np.linalg.norm(state[3][:2]));yaw=float(state[4][2])
        command=self.control.tick(speed,yaw)
        write_started,written=self._write(command)
        snapshot=self.control.snapshot or {}
        row=dict(sim_time_s=self.sim_time_s,wall_monotonic_s=written,applied_vw=np.asarray(command).tolist(),
            measured_speed_m_s=speed,measured_yaw_rate_rad_s=yaw,
            write_started_s=write_started,write_completed_s=written,
            control_sample_wall_s=snapshot.get('wall_monotonic_s'),
            source_sequence=snapshot.get('lease_source_sequence'),
            source_capture_wall_s=snapshot.get('lease_capture_wall_s'),
            world_version=self.control.version,mailbox_reason=snapshot.get('lease_reason'),
            packet_accepted=None,physics_continues_during_inference=True,
            native_write_ack_scope='engine_api_returned_not_physical_wheel_feedback',
            engine_thread_id=self.owner_thread,independent_of_cooperative_capture_await=True)
        self.rows.append(row)
        if self.observe is not None and self.observe(row,state) is False:
            self.control.stop();self._write(np.zeros(2));self.running=False
            return
        self.step();self.steps+=1
        if self.sim_clock is not None and abs(self.sim_clock()-self.sim_origin-self.sim_time_s)>1e-5:
            raise RuntimeError('Native physics step differs from certified control interval')

    async def _run(self):
        try:
            next_tick=self.clock()
            while self.running:
                delay=next_tick-self.clock()
                if delay>0:await asyncio.sleep(delay)
                if not self.running:break
                self.tick()
                # No fast catch-up ramps or extra physics under an old lease.
                next_tick=self.clock()+1/self.hz
        except BaseException as error:
            self.error=error;self.running=False
            self.control.stop()
            self._write(np.zeros(2))
            raise

    def start(self):
        if self.task is not None and not self.task.done():raise RuntimeError('Native pump already running')
        self.running=True;self.task=asyncio.create_task(self._run())

    def check(self):
        if self.error is not None:raise RuntimeError('Native actuator pump failed') from self.error

    async def halt(self):
        self.running=False
        try:
            if self.task is not None:await self.task
        finally:
            self.control.stop();self._write(np.zeros(2))

    def replace_control(self,control):
        if self.running:raise RuntimeError('Stop native writes before replacing control session')
        self.control=control;self.last_write=None;self.error=None
