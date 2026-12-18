"""Run on the Isaac host. One fast-map experiment per new output directory."""
import argparse,json,os,socket,subprocess,time,shutil,hashlib
from pathlib import Path
SOURCE=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('FEMTO_WORKSPACE',str(SOURCE)))
ISAAC=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')


def bootstrap_after_app_ready(log_path,port,code,receipt_path):
    # Extension registration precedes application readiness. Starting USD /
    # renderer work during that interval can stall the very first frame.
    if not any(line.rstrip().endswith(' app ready') for line in log_path.read_text(errors='replace').splitlines()):
        return None
    try:
        with socket.create_connection(('127.0.0.1',port),timeout=2) as s:
            s.settimeout(20);s.sendall(code.encode());s.shutdown(socket.SHUT_WR);reply=b''
            while True:
                data=s.recv(65536)
                if not data:break
                reply+=data
        response=reply.decode();receipt_path.write_text(response);return response
    except (OSError,TimeoutError):
        return None


def resolve_navigation_profile(source, profile, explicit_name):
    legacy={'rgbd-stage2-nav3d-v3','rgbd-stage2-nav3d-v4','rgbd-stage2-nav3d-v5'}
    if not explicit_name and profile not in legacy:
        raise ValueError('Development profiles require an explicit frozen configuration file')
    config_name=explicit_name or 'femto_stage2_nav3d_'+profile.rsplit('-',1)[-1]+'.json'
    if Path(config_name).name!=config_name or not config_name.endswith('.json'):
        raise ValueError('Use a file in the frozen navigation config directory')
    config_file=source/'depth_method/config'/config_name
    if json.loads(config_file.read_text())['revision']!=profile:
        raise ValueError('Selected config does not match navigation profile')
    return config_name,config_file


def native_snapshot_paths(source):
    """All runtime sources, including the optional exact ray raster kernel."""
    source=Path(source)
    baseline=json.loads((ROOT/'our_method/docs/v8final_registration_20261029/before_manifest.json').read_text())
    paths=[]
    for directory in ('femto_dev','rgbd_v2','adapters','evaluation','rgbdnav'):
        paths+=list((source/'depth_method'/directory).glob('*.py'))
    paths+=list((source/'depth_method/assets').glob('femto_nominal_self_depth.*'))
    paths+=list((source/'depth_method/config').glob('femto*.json'))
    paths+=[source/'depth_method/config/method_v1.json',source/'depth_method/rgbd_v2/ray_raster.c',
            source/'depth_method/rgbd_v2/depth_projection.c']
    paths+=[source/'depth_method/scripts'/name for name in (
        'launch_femto_nav3d.py','native_process_lifecycle.py','replay_nav3d_leases.py','run_femto_nav3d_native.py',
        'serve_femto_three_stage_semantics.py','serve_depth_v2_system.py','serve_depth_v2_control.py')]
    paths+=[source/'our_method'/name for name in baseline['frozen_runtime_source_sha256']]
    return paths


def main():
    from native_process_lifecycle import receipt
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--case-id',required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--port-offset',type=int,choices=[0,20],default=0);p.add_argument('--speed',type=float,default=.6);p.add_argument('--scope',choices=['startup','navigation'],default='navigation');p.add_argument('--duration',type=float,default=150.);p.add_argument('--detector',action='store_true');p.add_argument('--goal-profile',default='rgbd-stage2-nav3d-v5');p.add_argument('--nav3d-config-name');p.add_argument('--restore-session',type=Path);p.add_argument('--peek-side',type=int,choices=[-1,0,1],default=0);p.add_argument('--runtime-probe',action='store_true');p.add_argument('--runtime-step-diagnosis',action='store_true');a=p.parse_args()
    config_name,config_file=resolve_navigation_profile(SOURCE,a.goal_profile,a.nav3d_config_name)
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);port=19680+a.gpu+a.port_offset
    (out/'launcher_process.json').write_text(json.dumps(receipt(os.getpid()),indent=2)+'\n')
    def cancelled():
        if (out/'CANCEL_LAUNCH').exists():raise RuntimeError('Owned launcher cancellation requested')
    # A preceding case may have written its result before Kit finishes
    # teardown. Never inject this case into another live process's server.
    port_wait_started=time.monotonic()
    while True:
        cancelled()
        try:
            with socket.create_connection(('127.0.0.1',port),timeout=.3):pass
        except OSError:break
        if time.monotonic()-port_wait_started>120:raise TimeoutError('Native slot still owns its preceding Python server')
        time.sleep(1.)
    scene=ROOT/'depth_method/scenes/classroom_femto_nav.usda'
    config={'workspace':str(ROOT),'policy_root':str(out/'source_snapshot/depth_method'),'case_id':a.case_id,'cases':str(a.cases.resolve()),'scene':str(scene),'scope':a.scope,'speed_rad_s':a.speed,'duration_s':a.duration,'semantic_detector':a.detector,'goal_profile':a.goal_profile,'peek_side':a.peek_side,'port_offset':a.port_offset,'restore_session':None if a.restore_session is None else str(a.restore_session.resolve()),'infrastructure_variant':'wait_app_ready_single_rpc_bootstrap'}
    config['runtime_probe']=a.runtime_probe or a.runtime_step_diagnosis
    config['runtime_step_diagnosis']=a.runtime_step_diagnosis
    config.update(nav3d_config_file=config_name,nav3d_config_sha256=hashlib.sha256(config_file.read_bytes()).hexdigest())
    (out/'run_config.json').write_text(json.dumps(config,indent=2)+'\n');snap=out/'source_snapshot';snap.mkdir()
    paths=native_snapshot_paths(SOURCE)
    hashes={}
    for path in paths:
        cancelled()
        rel=path.relative_to(SOURCE);dest=snap/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest);hashes[str(rel)]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    env=os.environ.copy()
    for k in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env.pop(k,None)
    rt=Path.home()/'.local/share/isaacsim-nvidia-580.105.08';uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    env.update(CUDA_VISIBLE_DEVICES=uuids[a.gpu].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',LD_LIBRARY_PATH=str(rt/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),VK_ICD_FILENAMES=str(rt/'nvidia-egl-icd.json'),__EGL_VENDOR_LIBRARY_FILENAMES=str(rt/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PXR_WORK_THREAD_LIMIT='8',PYTHONUNBUFFERED='1',FEMTO_STARTUP_OUTPUT=str(out),XDG_CACHE_HOME=f'/workspace/wam_nav_recollection/cache/gpu{a.gpu}_slot{a.port_offset}')
    script=snap/'depth_method/scripts/run_femto_nav3d_native.py'
    cmd=[str(ISAAC/'isaac-sim.sh'),'--no-window','--no-ros-env','--/app/extensions/excluded/0=isaacsim.robot.policy.examples','--/isaac/startup/ros_bridge_extension=','--enable','isaacsim.code_editor.python_server','--/exts/isaacsim.code_editor.python_server/host=127.0.0.1',f'--/exts/isaacsim.code_editor.python_server/port={port}',f'--/exts/omni.services.transport.server.http/port={port+1000}','--/exts/omni.services.transport.server.http/host=127.0.0.1','--/plugins/carb.tasking.plugin/threadCount=8','--/plugins/omni.tbb.globalcontrol/maxThreadCount=8','--/renderer/multiGpu/enabled=false',f'--/renderer/activeGpu={a.gpu}','--/physics/cudaDevice=0','--/ngx/enabled=true','--/rtx/post/aa/op=0','--/rtx-transient/dlssg/enabled=false','--/app/file/ignoreUnsavedOnExit=true','--/app/settings/persistent=false']
    cancelled()
    with (out/'isaac.log').open('w') as log:proc=subprocess.Popen(cmd,cwd=ISAAC,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (out/'launch.json').write_text(json.dumps(dict(receipt(proc.pid),gpu=a.gpu,command=cmd),indent=2)+'\n')
    code='from pathlib import Path\nexec(compile(Path('+repr(str(script))+').read_text(),'+repr(str(script))+',"exec"))\n';started=time.monotonic()
    while time.monotonic()-started<180:
        cancelled()
        if (out/'progress.json').exists():print('Started '+a.case_id,flush=True);return
        response=bootstrap_after_app_ready(out/'isaac.log',port,code,out/'bootstrap_receipt.json')
        if response is not None:print(response,flush=True);return
        time.sleep(2)
    raise RuntimeError('Isaac bootstrap timed out')


if __name__=='__main__':main()
