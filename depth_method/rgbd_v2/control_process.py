"""A dedicated actuator process keeps ticking while capture/render is blocked."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import time
import traceback
import uuid
import numpy as np
from .control_receiver import CameraReceiver
from .system import SystemControl,atomic_json,clock_domain
from .timing_window import IntervalWindow


MAX_CONTROL_SAMPLE_AGE_S=.12


def expire_delayed_cycle(control,scheduled,awakened,stop_time):
    """A delayed executor cannot resume a certificate captured before recovery."""
    if awakened-scheduled>MAX_CONTROL_SAMPLE_AGE_S:
        control.stop()
        control.last_reason='control_deadline_missed'
        return max(stop_time,awakened)
    return stop_time


def expire_delayed_publication(control,ticked,published,stop_time):
    """Slow publication cannot leave a pre-stall certificate eligible to resume."""
    if published-ticked>MAX_CONTROL_SAMPLE_AGE_S:
        control.stop()
        control.last_reason='control_publication_deadline_missed'
        return max(stop_time,published)
    return stop_time


class ControlProcessClient:
    def __init__(self,folder,config,epoch,python_command,script):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=False)
        # Capture archives live on shared storage. The control clock must not
        # block on its metadata or flush latency on every 30 Hz iteration.
        self.ipc=Path(tempfile.mkdtemp(prefix='depth-v2-control-',dir='/dev/shm'))
        self.epoch=epoch;self.config=config;self.applied=np.zeros(2);self.last_reason='control_starting'
        self.version=None;self.ticks=[];self.snapshot=None;self.closed=False;self.feedback_sequence=0
        self.stop_time=-np.inf;self.local_rejections=[]
        self.intervals=IntervalWindow(9999)
        self.log=(self.folder/'process.log').open('w')
        job=dict(config=config,epoch=epoch,clock_domain=clock_domain(),hot_ipc_location='host_tmpfs')
        atomic_json(self.folder/'config.json',job);atomic_json(self.ipc/'config.json',job)
        atomic_json(self.folder/'ipc_location.json',dict(path=str(self.ipc),host_clock_domain=clock_domain()))
        self.process=subprocess.Popen([*python_command,str(script),'--folder',str(self.ipc)],
            stdout=self.log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                                                           PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1'))

    def read(self):
        failure=self.ipc/'failure.json'
        if failure.exists():raise RuntimeError(failure.read_text())
        if self.process.poll() is not None and not self.closed:raise RuntimeError('Independent control process exited')
        path=self.ipc/'latest_control.json'
        if path.exists():
            value=json.loads(path.read_text())
            if value['epoch']!=self.epoch or value['clock_domain']!=clock_domain():
                raise RuntimeError('Independent control session or clock mismatch')
            self.snapshot=value;self.version=value['world_version']
        return self.snapshot

    @property
    def ready(self):
        self.read();return (self.ipc/'ready.json').exists()

    def offer_nowait(self,packet):
        # Invalid clock/session evidence has no reason to wait for a periodic
        # worker round-trip. The worker repeats these checks independently.
        reason=None
        if packet.get('source_clock_domain')!=clock_domain():reason='foreign_source_clock_domain'
        captured=packet.get('observation_wall_monotonic_s')
        if (reason is None and isinstance(captured,(int,float)) and
                captured<self.stop_time):reason='source_precedes_emergency_stop'
        if reason is not None:
            self.stop();now=time.perf_counter();self.last_reason=reason
            self.local_rejections.append(dict(sequence=packet.get('observation_sequence'),
                reason=reason,wall_s=now,capture_wall_s=captured,accepted=False))
            return dict(accepted=False,reason=reason,admission_wall_s=now,control_applied_vw=[0.,0.])
        from .execution_packet import execution_packet
        atomic_json(self.ipc/'latest_packet.json',execution_packet(packet))
        return dict(accepted=None,reason='admission_pending',observation_sequence=packet.get('observation_sequence'))

    async def offer_async(self,packet,timeout=.2):
        immediate=self.offer_nowait(packet)
        if immediate['accepted'] is False:return immediate
        deadline=time.perf_counter()+timeout
        while time.perf_counter()<deadline:
            record=self.read()
            if record is not None and record['offer_sequence']==packet['observation_sequence']:
                self.last_reason=record['offer_reason']
                return dict(accepted=record['offer_accepted'],reason=self.last_reason,
                            admission_wall_s=record['offer_wall_s'],control_applied_vw=record['applied_vw'])
            await asyncio.sleep(.003)
        self.stop();self.last_reason='control_admission_timeout'
        return dict(accepted=False,reason=self.last_reason,admission_wall_s=time.perf_counter(),control_applied_vw=[0.,0.])

    def tick(self,speed,yaw_rate):
        now=time.perf_counter();self.feedback_sequence+=1
        previous=self.applied.copy()
        atomic_json(self.ipc/'latest_feedback.json',dict(sequence=self.feedback_sequence,time_s=now,
            applied_vw=previous.tolist(),speed_m_s=float(speed),yaw_rate_rad_s=float(yaw_rate),clock_domain=clock_domain()))
        record=self.read();checked_at=time.perf_counter();command=np.zeros(2)
        # A blocked IPC read must not make an old sample look current by using
        # the timestamp taken before feedback publication and command retrieval.
        if (record is not None and
                record['wall_monotonic_s']>=getattr(self,'stop_time',-np.inf) and
                0<=checked_at-record['wall_monotonic_s']<=MAX_CONTROL_SAMPLE_AGE_S):
            candidate=np.asarray(record['applied_vw'],float)
            reference=np.asarray(record.get('driver_applied_precondition_vw',[]),float)
            cutoff=getattr(self,'stop_time',-np.inf)
            source=record.get('lease_capture_wall_s')
            after_stop=(not np.isfinite(cutoff) or not candidate.any() or
                isinstance(source,(int,float)) and source>=cutoff)
            if (candidate.shape==(2,) and reference.shape==(2,) and np.isfinite([candidate,reference]).all()
                    and after_stop
                    and np.allclose(reference,previous,atol=1e-9,rtol=0.)
                    and 0<=candidate[0]<=.12 and abs(candidate[1])<=.6):
                command=candidate
        # Output samples are consumed by a separate transport. Missed samples
        # never authorize skipping the native actuator ramp on its next write.
        delta=np.asarray(self.config['execution']['max_command_delta_per_control'])
        command=previous+np.clip(command-previous,-delta,delta)
        self.applied=command.copy()
        if self.ticks:self.intervals.append(checked_at-self.ticks[-1])
        self.ticks.append(checked_at)
        if len(self.ticks)>10000:self.ticks=self.ticks[-10000:]
        return command.copy()

    wheel_rates=staticmethod(CameraReceiver.wheel_rates)

    def stop(self):
        if not self.closed:
            self.stop_time=max(self.stop_time,time.perf_counter())
            atomic_json(self.ipc/'emergency_stop.json',dict(token=uuid.uuid4().hex,time_s=self.stop_time))
        self.applied[:]=0.

    def diagnostics(self):
        if not self.closed:self.read()
        result={} if self.snapshot is None else dict(self.snapshot['diagnostics'])
        result.update(independent_control_process=True,driver_update_count=len(self.ticks),
            driver_update_interval_p99_ms=self.intervals.percentile(99,scale=1000.),
            last_reason=self.last_reason,driver_transport='provided_by_client_loop',
            physical_robot_driver_connected=False,hot_control_ipc='host_tmpfs')
        return result

    def close(self):
        if self.closed:return
        self.stop();(self.ipc/'STOP').touch();self.closed=True
        try:self.process.wait(timeout=10.)
        except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=5.)
        path=self.ipc/'latest_control.json'
        if path.exists():self.snapshot=json.loads(path.read_text())
        for artifact in self.ipc.iterdir():shutil.copy2(artifact,self.folder/artifact.name)
        atomic_json(self.folder/'client_rejections.json',self.local_rejections)
        shutil.rmtree(self.ipc)
        self.log.close()


def serve_control(folder):
    folder=Path(folder);control=None
    try:
        job=json.loads((folder/'config.json').read_text())
        if job['clock_domain']!=clock_domain():raise ValueError('Independent control clock domain differs')
        control=SystemControl(job['config'],job['epoch']);interval=1/job['config']['execution']['control_hz']
        sequence=-1;feedback=None;stop_token=None;stop_time=-np.inf
        receipt=dict(sequence=None,accepted=None,reason='no_packet',wall_s=None)
        next_tick=time.perf_counter();row={}
        with (folder/'ticks.jsonl').open('w') as ticks,(folder/'admissions.jsonl').open('w') as admissions, \
                (folder/'timing.jsonl').open('w') as timing:
            while not (folder/'STOP').exists():
                scheduled=next_tick
                wait_started=time.perf_counter()
                delay=next_tick-wait_started
                if delay>0:time.sleep(delay)
                awakened=time.perf_counter()
                stop_time=expire_delayed_cycle(control,scheduled,awakened,stop_time)
                feedback_path=folder/'latest_feedback.json'
                if feedback_path.exists():
                    current=json.loads(feedback_path.read_text())
                    if current['clock_domain']!=clock_domain():raise ValueError('Feedback clock domain differs')
                    if not np.isfinite([current['time_s'],current['speed_m_s'],current['yaw_rate_rad_s']]).all():
                        raise ValueError('Nonfinite actuator feedback')
                    applied=np.asarray(current['applied_vw'],float)
                    if applied.shape!=(2,) or not np.isfinite(applied).all():raise ValueError('Invalid delivered actuator state')
                    feedback=current
                    # Only acknowledged wheel writes advance the ramp state.
                    # Repeated controller ticks cannot invent actuator motion.
                    control.receiver.applied=applied.copy()
                stop_path=folder/'emergency_stop.json'
                if stop_path.exists():
                    stop=json.loads(stop_path.read_text())
                    if stop['token']!=stop_token:
                        stop_token=stop['token'];stop_time=max(stop_time,stop['time_s']);control.stop()
                packet_path=folder/'latest_packet.json'
                if packet_path.exists():
                    packet=json.loads(packet_path.read_text());seq=packet.get('observation_sequence',-1)
                    if isinstance(seq,int) and seq>sequence:
                        sequence=seq;offered=time.perf_counter()
                        accepted=False
                        if packet.get('source_clock_domain')!=clock_domain():
                            control.stop();control.last_reason='foreign_source_clock_domain'
                        elif packet.get('observation_wall_monotonic_s',-np.inf)>=stop_time:
                            accepted=control.offer(packet)
                        else:control.stop();control.last_reason='source_precedes_emergency_stop'
                        receipt=dict(sequence=seq,accepted=bool(accepted),reason=control.last_reason,wall_s=offered)
                        admissions.write(json.dumps(receipt)+'\n');admissions.flush()
                now=time.perf_counter()
                feedback_valid=bool(feedback is not None and 0<=now-feedback['time_s']<=.2)
                if not feedback_valid:control.stop()
                speed=0. if feedback is None else feedback['speed_m_s']
                yaw=0. if feedback is None else feedback['yaw_rate_rad_s']
                command=control.tick(speed,yaw)
                computed=time.perf_counter()
                live=control.bridge.mailbox.packet
                row=dict(epoch=job['epoch'],clock_domain=clock_domain(),wall_monotonic_s=control.ticks[-1],
                    applied_vw=command.tolist(),world_version=control.version,feedback_current=feedback_valid,
                    driver_applied_precondition_vw=([0.,0.] if feedback is None else feedback['applied_vw']),
                    feedback_sequence=None if feedback is None else feedback['sequence'],
                    offer_sequence=receipt['sequence'],offer_accepted=receipt['accepted'],offer_reason=receipt['reason'],
                    offer_wall_s=receipt['wall_s'],diagnostics=control.diagnostics(),
                    lease_active=live is not None,
                    lease_source_sequence=None if live is None else live['observation_sequence'],
                    lease_capture_wall_s=None if live is None else live['observation_wall_monotonic_s'],
                    lease_valid_for_s=None if live is None else live['valid_for_s'])
                row['lease_reason']=control.bridge.mailbox.last_reason
                ticks.write(json.dumps(row)+'\n');ticks.flush();atomic_json(folder/'latest_control.json',row)
                published=time.perf_counter()
                stop_time=expire_delayed_publication(control,control.ticks[-1],published,stop_time)
                # Diagnostic timestamps never renew a lease or replace capture
                # time. Keep scheduling, computation and publication separate.
                timing.write(json.dumps(dict(scheduled_s=scheduled,awakened_s=awakened,
                    wait_started_s=wait_started,requested_wait_s=max(0.,delay),
                    wait_overshoot_s=max(0.,awakened-scheduled) if delay>0 else 0.,
                    carried_lateness_s=max(0.,wait_started-scheduled),
                    cycle_start_lateness_s=max(0.,awakened-scheduled),
                    control_tick_s=control.ticks[-1],computed_s=computed,published_s=published,
                    # Retain the initial diagnostic alias for archived readers.
                    # This includes late entry after prior publication work.
                    wake_lateness_s=max(0.,awakened-scheduled),
                    input_and_control_s=computed-awakened,publication_s=published-computed,
                    source_cutoff_s=None if not np.isfinite(stop_time) else stop_time,
                    deadline_missed=awakened-scheduled>MAX_CONTROL_SAMPLE_AGE_S,
                    publication_deadline_missed=published-control.ticks[-1]>MAX_CONTROL_SAMPLE_AGE_S,
                    lease_active=row['lease_active'],applied_vw=row['applied_vw']))+'\n')
                timing.flush()
                if not (folder/'ready.json').exists():atomic_json(folder/'ready.json',dict(pid=os.getpid(),clock_domain=clock_domain()))
                next_tick=control.ticks[-1]+interval+1e-5
            control.stop()
            # Complete the existing bounded ramp, rather than extending a lease.
            delta=np.asarray(job['config']['execution']['max_command_delta_per_control'])
            count=int(np.ceil(np.max(abs(control.receiver.applied)/delta)))+2
            for _ in range(count):
                time.sleep(max(0.,next_tick-time.perf_counter()))
                command=control.tick(0.,0.);next_tick=control.ticks[-1]+interval+1e-5
                row=dict(row,wall_monotonic_s=control.ticks[-1],applied_vw=command.tolist(),
                         diagnostics=control.diagnostics(),feedback_current=False,lease_active=False,
                         lease_source_sequence=None,lease_capture_wall_s=None,lease_valid_for_s=None)
                ticks.write(json.dumps(row)+'\n');ticks.flush();atomic_json(folder/'latest_control.json',row)
        atomic_json(folder/'completion.json',dict(stopped=True,diagnostics=control.diagnostics(),
                                                final_applied_vw=control.receiver.applied.tolist()))
    except Exception:
        if control is not None:control.stop()
        atomic_json(folder/'failure.json',dict(error=traceback.format_exc()));raise
