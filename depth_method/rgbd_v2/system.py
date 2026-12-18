"""Process-separated inference and monotonic control with bounded mailboxes."""
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
import tempfile
import shutil
import numpy as np
from adapters.async_control import AsyncControlBridge
from .control_receiver import Nav3DReceiver


def atomic_json(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False)+'\n');temporary.replace(path)


@lru_cache(maxsize=1)
def _clock_domain_identity(pid):
    boot=Path('/proc/sys/kernel/random/boot_id')
    return os.uname().nodename,boot.read_text().strip() if boot.exists() else ''


def clock_domain():
    # Process/boot identity is immutable for a session. Return a fresh mapping
    # so a rejected packet cannot mutate subsequent valid clock identities.
    host,boot=_clock_domain_identity(os.getpid())
    return dict(host=host,boot_id=boot,clock='perf_counter_monotonic')


class NavigationWorkerClient:
    def __init__(self,folder,config,category,python_command,service_script,detector=False,restore=None):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.hot_frames=bool(config['development']['stage2_navigation'].get('depth_v2',{}).get('system',{}).get('hot_frame_transport',False))
        self.ipc=(Path(tempfile.mkdtemp(prefix='depth-v2-camera-',dir='/dev/shm')) if self.hot_frames else self.folder)
        self.epoch=str(uuid.uuid4());self.last_result=-1;self.last_execution=-1;self.closed=False;self.category=category;self.leg=0
        self.log=(self.folder/'worker.log').open('w')
        job=dict(config=config,category=category,epoch=self.epoch,
            detector=detector,restore_session=restore,clock_domain=clock_domain(),
            archive_root=str(self.folder.parent),artifact_folder=str(self.folder),hot_frame_transport=self.hot_frames)
        atomic_json(self.folder/'worker_config.json',job)
        if self.hot_frames:atomic_json(self.ipc/'worker_config.json',job)
        self.process=subprocess.Popen([*python_command,str(service_script),'--folder',str(self.ipc)],
            stdout=self.log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1'))
        self.started_wall=time.perf_counter()

    def submit(self,sequence,time_s,capture_wall,applied,rgb=None,depth=None):
        if self.closed:raise RuntimeError('Worker is closed')
        source=dict(sequence=int(sequence),time_s=float(time_s),
            capture_wall_s=float(capture_wall),applied_vw=np.asarray(applied,float).tolist(),
            task_epoch=self.epoch,category=self.category,clock_domain=clock_domain())
        if self.hot_frames:
            if rgb is None or depth is None:raise ValueError('Hot frame transport requires original arrays')
            from .frame_transport import publish_frame
            source['frame_file']=publish_frame(self.ipc,sequence,rgb,depth)
        atomic_json(self.ipc/'latest_frame.json',source)

    def poll(self):
        failure=self.ipc/'worker_failure.json'
        if failure.exists():raise RuntimeError(failure.read_text())
        if self.process.poll() is not None and not self.closed:raise RuntimeError('Navigation worker exited unexpectedly')
        result=self.ipc/'latest_result.json'
        if not result.exists():return None
        packet=json.loads(result.read_text());sequence=packet['observation_sequence']
        if sequence<=self.last_result:return None
        if packet['epoch']!=self.epoch:return None
        self.last_result=sequence;self.leg=packet.get('leg',self.leg);return packet

    def set_goal(self,category):
        self.epoch=str(uuid.uuid4());self.category=category;self.leg+=1
        atomic_json(self.ipc/'goal_request.json',dict(category=category,epoch=self.epoch,leg=self.leg))

    def poll_execution(self):
        failure=self.ipc/'worker_failure.json'
        if failure.exists():raise RuntimeError(failure.read_text())
        if self.process.poll() is not None and not self.closed:raise RuntimeError('Navigation worker exited unexpectedly')
        path=self.ipc/'latest_execution.json'
        if not path.exists():return None
        packet=json.loads(path.read_text());sequence=packet['observation_sequence']
        if packet['epoch']!=self.epoch or sequence<=self.last_execution:return None
        self.last_execution=sequence;return packet

    def close(self):
        if self.closed:return
        self.closed=True;(self.ipc/'STOP').touch()
        try:self.process.wait(timeout=30.)
        except subprocess.TimeoutExpired:
            self.process.terminate();self.process.wait(timeout=10.)
        if self.hot_frames:
            for path in self.ipc.glob('*.json'):shutil.copy2(path,self.folder/path.name)
            shutil.rmtree(self.ipc)
        self.log.close()


class SystemControl:
    """Called only by the driver loop; the policy worker cannot tick actuators."""
    def __init__(self,config,epoch,clock=time.perf_counter):
        self.receiver=Nav3DReceiver(config,epoch);self.bridge=AsyncControlBridge(self.receiver,epoch,clock=clock)
        self.epoch=epoch;self.clock=clock;self.last_sequence=-1;self.version=None
        self.accepted=0;self.rejected=0;self.last_reason='no_packet';self.ticks=[]
        from .timing_window import IntervalWindow
        self.intervals=IntervalWindow(9999)

    def offer(self,packet):
        try:
            previous=np.asarray(packet['receiver_applied_vw'],float)
            command=np.asarray(packet['command_vw'],float)
            version=(int(packet['geometry_epoch']),int(packet['map_revision']))
            if (packet['epoch']!=self.epoch or packet['observation_sequence']<=self.last_sequence or
                    previous.shape!=(2,) or command.shape!=(2,) or not np.isfinite([previous,command]).all() or
                    self.version is not None and version<self.version):raise ValueError('epoch_sequence_or_version')
            self.last_sequence=packet['observation_sequence'];self.version=version
            self.bridge.update_world_version(*version)
            # Brake certificates depend on the captured actuator state. A
            # changed state requires a new certificate, never a timestamp fix.
            if command.any() and not np.allclose(previous,self.receiver.applied,atol=1e-9,rtol=0.):
                raise ValueError('actuator_precondition_changed')
            accepted=self.bridge.submit(packet)
            self.last_reason=self.bridge.mailbox.last_reason
        except (KeyError,TypeError,ValueError,OverflowError) as error:
            accepted=False;self.last_reason=str(error)
        if accepted:self.accepted+=1
        else:
            self.rejected+=1
            # A rejected fresh state cannot leave an older command live.
            self.bridge.mailbox.packet=None;self.receiver.lease.cancel()
        return accepted

    def tick(self,speed,yaw_rate):
        command=self.bridge.tick(speed,yaw_rate)
        # The receiver records the actual ramp evaluation time. An earlier
        # wrapper timestamp could schedule the next ramp too soon after a
        # delayed bridge/clock call.
        now=self.receiver.last_tick
        if self.ticks:self.intervals.append(now-self.ticks[-1])
        self.ticks.append(now)
        if len(self.ticks)>10000:self.ticks=self.ticks[-10000:]
        return command

    def stop(self):
        self.bridge.mailbox.packet=None;self.receiver.lease.cancel()

    def diagnostics(self):
        return dict(accepted_packets=self.accepted,rejected_packets=self.rejected,last_reason=self.last_reason,
            control_tick_count=len(self.ticks),control_interval_p99_ms=self.intervals.percentile(99,scale=1000.),
            lease_clock='actual_capture_perf_counter',inference_owns_actuation=False)
