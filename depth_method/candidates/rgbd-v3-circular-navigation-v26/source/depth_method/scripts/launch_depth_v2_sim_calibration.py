"""Launch the independent depth-proxy calibration on an unused Isaac GPU."""
import argparse,hashlib,json,os,socket,subprocess,time,shutil
from pathlib import Path
from launch_femto_nav3d import bootstrap_after_app_ready


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpu',type=int,default=0);args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).with_name('run_depth_v2_sim_calibration_native.py')
    target=out/'source.py';shutil.copy2(source,target)
    isaac=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release');port=19680+args.gpu
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Selected calibration GPU server port is occupied')
    env=os.environ.copy()
    for key in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env.pop(key,None)
    rt=Path.home()/'.local/share/isaacsim-nvidia-580.105.08'
    uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    env.update(CUDA_VISIBLE_DEVICES=uuids[args.gpu].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',
        LD_LIBRARY_PATH=str(rt/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),
        VK_ICD_FILENAMES=str(rt/'nvidia-egl-icd.json'),
        __EGL_VENDOR_LIBRARY_FILENAMES=str(rt/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',DEPTH_V2_CALIBRATION_OUTPUT=str(out))
    cmd=[str(isaac/'isaac-sim.sh'),'--no-window','--no-ros-env',
        '--/app/extensions/excluded/0=isaacsim.robot.policy.examples','--/isaac/startup/ros_bridge_extension=',
        '--enable','isaacsim.code_editor.python_server','--/exts/isaacsim.code_editor.python_server/host=127.0.0.1',
        f'--/exts/isaacsim.code_editor.python_server/port={port}',
        f'--/exts/omni.services.transport.server.http/port={port+1000}',
        '--/exts/omni.services.transport.server.http/host=127.0.0.1',
        '--/plugins/carb.tasking.plugin/threadCount=8','--/plugins/omni.tbb.globalcontrol/maxThreadCount=8',
        '--/renderer/multiGpu/enabled=false',f'--/renderer/activeGpu={args.gpu}',
        '--/rtx/post/aa/op=0','--/app/file/ignoreUnsavedOnExit=true','--/app/settings/persistent=false']
    with (out/'isaac.log').open('w') as log:
        process=subprocess.Popen(cmd,cwd=isaac,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (out/'launch.json').write_text(json.dumps(dict(pid=process.pid,gpu=args.gpu,command=cmd,
        source_sha256=hashlib.sha256(target.read_bytes()).hexdigest()),indent=2)+'\n')
    code='from pathlib import Path\nexec(compile(Path('+repr(str(target))+').read_text(),'+repr(str(target))+',"exec"))\n'
    began=time.monotonic()
    while time.monotonic()-began<180:
        if process.poll() is not None:raise RuntimeError('Calibration simulator exited before bootstrap')
        if (out/'progress.json').exists():print(json.dumps(dict(started=str(out),pid=process.pid)),flush=True);return
        reply=bootstrap_after_app_ready(out/'isaac.log',port,code,out/'bootstrap_receipt.json')
        if reply is not None:print(reply,flush=True);return
        time.sleep(2)
    raise TimeoutError('Calibration bootstrap timeout')


if __name__=='__main__':main()
