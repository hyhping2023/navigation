"""Fresh-process balanced comparison of the two non-mobile lit classroom exports.

Run on the Isaac host. Does not modify navigation releases or source exports.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time

ISAAC=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')


def write(path,value):
    path=Path(path);temporary=path.with_name('.'+path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def read_optional(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--port',type=int,default=20984);p.add_argument('--timeout',type=float,default=900.)
    p.add_argument('--light-exposure-ev',type=float,default=0.)
    a=p.parse_args();root=a.workspace.resolve();out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=False);(out/'source').mkdir()
    files=['audit_classroom_exports.py','benchmark_classroom_exports_native.py','benchmark_classroom_exports_standalone.py','run_classroom_export_comparison.py']
    for name in files:shutil.copy2(root/'scripts'/name,out/'source'/name)
    manifest={}
    for folder in ['high_detail','isaac_sim']:
        for path in sorted((root/'exports'/folder).rglob('*')):
            if path.is_file():
                h=hashlib.sha256()
                with path.open('rb') as s:
                    for block in iter(lambda:s.read(8*1024*1024),b''):h.update(block)
                manifest[str(path.relative_to(root))]=dict(bytes=path.stat().st_size,sha256=h.hexdigest())
    write(out/'input_manifest.json',manifest)
    order=['high_detail','isaac_sim','isaac_sim','high_detail','high_detail','isaac_sim']
    protocol=dict(order=order,fresh_processes=True,automatic_retry=False,preflight='Separate process, excluded from all timed trials',lights='17 original lights enabled; no added fill lights',
        light_exposure_offset_ev=a.light_exposure_ev,
        gpu=a.gpu,physics_dt_s=1/120,physics_steps=1200,physics_warm_steps=120,
        render_frames=80,warm_frames=32,render_subframes=2,rgb_resolution=[1280,720],depth_resolution=[512,512],
        matched_colliders=10,dynamic_boxes=8,renderer='RayTracedLighting',anti_aliasing=0,
        shader_cache='Shared existing GPU-local shader cache; OS/NFS caches not flushed; not a cold-start storage benchmark',
        scope='Both non-mobile scene assets only; no robot navigation or model inference',
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(out/'protocol.json',protocol)
    trials=[]
    for index,variant in [(-1,'high_detail')]+list(enumerate(order)):
        memory=subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip()
        if int(memory)<12000:raise RuntimeError('Selected GPU has less than12GB free; no other process will be stopped')
        trial=out/('preflight' if index<0 else f'trial_{index+1:02d}_{variant}');trial.mkdir()
        write(trial/'job.json',dict(workspace=str(root),variant=variant,trial=index+1,audit=index<0,
            physics_steps=1200,render_frames=80,warm_frames=32,subframes=2,
            light_exposure_offset_ev=a.light_exposure_ev,
            gpu=a.gpu,standalone=True,preflight_only=index<0))
        env=os.environ.copy()
        for key in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env.pop(key,None)
        runtime=Path.home()/'.local/share/isaacsim-nvidia-580.105.08'
        uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
        env.update(CUDA_VISIBLE_DEVICES=uuids[a.gpu].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',
            LD_LIBRARY_PATH=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),
            VK_ICD_FILENAMES=str(runtime/'nvidia-egl-icd.json'),
            __EGL_VENDOR_LIBRARY_FILENAMES=str(runtime/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),
            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PXR_WORK_THREAD_LIMIT='8',
            PYTHONUNBUFFERED='1',CLASSROOM_BENCH_OUTPUT=str(trial),
            XDG_CACHE_HOME=f'/workspace/wam_nav_recollection/cache/gpu{a.gpu}_classroom_benchmark')
        command=[str(ISAAC/'python.sh'),'--no-ros-env',str(out/'source/benchmark_classroom_exports_standalone.py')]
        started=time.perf_counter();sent=False;ready_s=None;injected_s=None
        with (trial/'isaac.log').open('w') as log, (trial/'gpu_samples.csv').open('w') as telemetry:
            proc=subprocess.Popen(command,cwd=ISAAC,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            monitor=subprocess.Popen(['nvidia-smi',f'--id={a.gpu}','--query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw',
                '--format=csv,noheader','-l','1'],stdout=telemetry,stderr=subprocess.DEVNULL)
            write(trial/'process.json',dict(pid=proc.pid,command=command,gpu=a.gpu))
            try:
                while proc.poll() is None:
                    elapsed=time.perf_counter()-started
                    if elapsed>a.timeout:raise TimeoutError(f'Owned benchmark process exceeded{a.timeout}s')
                    if ready_s is None and (trial/'bootstrap.json').exists():
                        bootstrap=read_optional(trial/'bootstrap.json')
                        if bootstrap:ready_s=bootstrap['app_ready_s']
                    write(out/'progress.json',dict(trial=index+1,variant=variant,elapsed_s=elapsed,
                        native_progress=read_optional(trial/'progress.json')))
                    time.sleep(1.)
                proc.wait()
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=20.)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                monitor.terminate();monitor.wait(timeout=10.)
        row=dict(trial=index+1,variant=variant,returncode=proc.returncode,app_ready_s=ready_s,
            injected_s=injected_s,process_wall_s=time.perf_counter()-started,
            result=json.loads((trial/'result.json').read_text()) if (trial/'result.json').exists() else None,
            failure=json.loads((trial/'failure.json').read_text()) if (trial/'failure.json').exists() else None)
        if index<0:write(out/'preflight_result.json',row)
        else:trials.append(row)
        write(out/'results.json',dict(protocol=protocol,trials=trials))
        print(json.dumps({k:row[k] for k in ['trial','variant','returncode','process_wall_s','failure']}) ,flush=True)
        if proc.returncode!=0 or not row['result'] or not row['result']['passed']:
            raise RuntimeError('Trial failed; record retained, no automatic retry')
    write(out/'completion.json',dict(passed=True,trials=len(trials),navigation_runs=0,model_calls=0,
        completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))


if __name__=='__main__':main()
