"""An independent process owns the clock; upstream queues cannot renew leases.

The driver receives bounded velocity requests via the output pipe. No robot
driver is connected by this module. Source time and world version are checked
at the control process, rather than upon completion of inference.
"""
from dataclasses import dataclass
import math
import multiprocessing as mp
import queue
import time
import numpy as np


@dataclass(frozen=True)
class CertifiedCommand:
    epoch: str
    source_sequence: int
    capture_monotonic_s: float
    world_version: tuple
    command_vw: tuple
    stage: int
    all_brakes_certified: bool
    lease_s: float = .2
    clock_id: str = 'local_monotonic'


class Admission:
    def __init__(self,epoch,clock=time.monotonic,clock_id='local_monotonic'):
        self.epoch=epoch;self.clock=clock;self.world_version=None;self.packet=None
        self.last_sequence=-1;self.last_reason='no_packet'
        self.clock_id=clock_id;self.last_clock=-math.inf

    def _now(self):
        now=float(self.clock())
        if not math.isfinite(now) or now<self.last_clock:
            self.packet=None;self.last_reason='clock_invalid_or_moved_backwards';return None
        self.last_clock=now;return now

    def update_version(self,version):
        version=tuple(version)
        if (len(version)!=2 or any(not isinstance(x,int) or isinstance(x,bool) or x<0 for x in version) or
                self.world_version is not None and version<self.world_version):
            raise ValueError('World version must be valid and monotonic within a session')
        self.world_version=version
        if self.packet and self.packet.world_version!=self.world_version:
            self.packet=None;self.last_reason='world_changed'

    def offer(self,packet):
        now=self._now()
        if now is None:return False
        if not isinstance(packet,CertifiedCommand):return False
        try:v,w=packet.command_vw
        except (TypeError,ValueError):return False
        vlimit=0. if packet.stage==1 else .03 if packet.stage==3 else .12
        wlimit=.6 if packet.stage==1 else .2 if packet.stage==3 else .4
        try:valid=(packet.epoch==self.epoch and packet.clock_id==self.clock_id and
               self.world_version is not None and packet.world_version==self.world_version and
               isinstance(packet.source_sequence,int) and not isinstance(packet.source_sequence,bool) and
               packet.source_sequence>self.last_sequence and packet.stage in (1,2,3) and
               np.isfinite([packet.capture_monotonic_s,packet.lease_s,v,w,now]).all() and
               0<packet.lease_s<=.2 and 0<=now-packet.capture_monotonic_s<packet.lease_s and
               0<=v<=vlimit and abs(w)<=wlimit and packet.all_brakes_certified is True)
        except (ValueError,TypeError):valid=False
        if not valid:self.last_reason='stale_unversioned_or_uncertified';return False
        self.packet=packet;self.last_sequence=packet.source_sequence;self.last_reason='current'
        return True

    def command(self):
        now=self._now()
        if now is None:return (0.,0.)
        if (self.packet is None or self.packet.world_version!=self.world_version or
                now-self.packet.capture_monotonic_s>=self.packet.lease_s):
            self.packet=None;self.last_reason='expired_or_missing';return (0.,0.)
        return self.packet.command_vw


def _control_process(inbox,outbox,stop,epoch,hz):
    outbox.cancel_join_thread()
    admission=Admission(epoch);interval=1./hz;next_tick=time.monotonic()
    while not stop.is_set():
        # Bounded draining prevents a flooding producer from starving ticks.
        for _ in range(16):
            if not inbox.poll():break
            try:event=inbox.recv()
            except EOFError:stop.set();break
            if isinstance(event,CertifiedCommand):admission.offer(event)
            elif isinstance(event,tuple) and event[0]=='version':admission.update_version(event[1])
        now=time.monotonic()
        if now>=next_tick:
            command=admission.command();packet=admission.packet
            expires=now if packet is None else packet.capture_monotonic_s+packet.lease_s
            result=(now,command,admission.last_reason,expires,admission.world_version)
            try:outbox.put_nowait(result)
            except queue.Full:pass
            next_tick=max(next_tick+interval,now+interval*.1)
        stop.wait(min(interval,max(0.,next_tick-time.monotonic())))
    try:outbox.put_nowait((time.monotonic(),(0.,0.),'controller_stopped',0.,admission.world_version))
    except queue.Full:pass


class IndependentController:
    def __init__(self,epoch,hz=30):
        if not isinstance(epoch,str) or not epoch or not math.isfinite(hz) or hz<=0:
            raise ValueError('A session and positive control rate are required')
        context=mp.get_context('spawn')
        child_in,self.inbox=context.Pipe(duplex=False)
        self.outbox=context.Queue(maxsize=4)
        self.stop_event=context.Event()
        self.process=context.Process(target=_control_process,
            args=(child_in,self.outbox,self.stop_event,epoch,hz),daemon=True)
        self.world_version=None

    def start(self):self.process.start()

    def submit(self,packet):self.inbox.send(packet)

    def update_version(self,version):
        self.world_version=tuple(version);self.inbox.send(('version',self.world_version))

    def read(self,timeout=.1):
        try:
            row=self.outbox.get(timeout=timeout)
            if time.monotonic()>=row[3] or row[4]!=self.world_version:
                return (row[0],(0.,0.),'delayed_output_expired_or_world_changed',*row[3:])
            return row
        except queue.Empty:return None

    def close(self):
        self.stop_event.set();self.process.join(timeout=3.)
        forced=False
        if self.process.is_alive():
            # This owned component emits requests only; readers independently
            # reject expired outputs. A stalled child must not block shutdown.
            forced=True;self.process.terminate();self.process.join(timeout=1.)
        if self.process.is_alive():self.process.kill();self.process.join(timeout=1.)
        if self.process.is_alive():raise RuntimeError('Owned independent control process could not be stopped')
        self.inbox.close();self.outbox.close()
        return dict(graceful=not forced,exitcode=self.process.exitcode,driver_connected=False)
