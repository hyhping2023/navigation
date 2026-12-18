"""Launch an isolated Isaac optical preview on the configured render host."""
import argparse
import json
import os
import socket
import subprocess
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
ISAAC=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); p.add_argument('--gpu',type=int,default=0); a=p.parse_args()
    out=a.output.resolve(); assert (out/'manifest.json').exists()
    assert not (out/'launch.json').exists(), 'Preserve earlier render attempts in a separate directory'
    port=19480+a.gpu; env=os.environ.copy()
    for k in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']: env.pop(k,None)
    runtime=Path.home()/'.local/share/isaacsim-nvidia-580.105.08'
    uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    env.update(CUDA_VISIBLE_DEVICES=uuids[a.gpu].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',LD_LIBRARY_PATH=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),VK_ICD_FILENAMES=str(runtime/'nvidia-egl-icd.json'),__EGL_VENDOR_LIBRARY_FILENAMES=str(runtime/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PXR_WORK_THREAD_LIMIT='8',FEMTO_PREVIEW_OUTPUT=str(out),XDG_CACHE_HOME=f'/workspace/wam_nav_recollection/cache/gpu{a.gpu}_slot0')
    script=ROOT/'depth_method/scripts/render_femto_mount_preview.py'
    cmd=[str(ISAAC/'isaac-sim.sh'),'--no-window','--no-ros-env','--/app/extensions/excluded/0=isaacsim.robot.policy.examples','--/isaac/startup/ros_bridge_extension=','--enable','isaacsim.code_editor.python_server','--/exts/isaacsim.code_editor.python_server/host=127.0.0.1',f'--/exts/isaacsim.code_editor.python_server/port={port}',f'--/exts/omni.services.transport.server.http/port={port+1000}','--/exts/omni.services.transport.server.http/host=127.0.0.1','--/plugins/carb.tasking.plugin/threadCount=8','--/plugins/omni.tbb.globalcontrol/maxThreadCount=8','--/renderer/multiGpu/enabled=false',f'--/renderer/activeGpu={a.gpu}','--/physics/cudaDevice=0','--/ngx/enabled=true','--/rtx/post/aa/op=0','--/rtx-transient/dlssg/enabled=false','--/app/window/width=1280','--/app/window/height=960','--/app/renderer/resolution/width=1280','--/app/renderer/resolution/height=960','--/app/file/ignoreUnsavedOnExit=true','--/app/settings/persistent=false','--exec',str(script)]
    with (out/'isaac.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=ISAAC,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (out/'launch.json').write_text(json.dumps({'pid':proc.pid,'gpu':a.gpu,'gpu_uuid':uuids[a.gpu].strip(),'command':cmd},indent=2)+'\n')
    code='from pathlib import Path\nexec(compile(Path('+repr(str(script))+').read_text(),'+repr(str(script))+',"exec"))\n'
    began=time.monotonic()
    while time.monotonic()-began<180:
        if (out/'progress.json').exists(): print('Preview started',flush=True); return
        if 'isaacsim.exp.full-' in (out/'isaac.log').read_text(errors='replace'):
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=2) as connection:
                    connection.settimeout(20); connection.sendall(code.encode()); connection.shutdown(socket.SHUT_WR)
                    response=b''
                    while True:
                        chunk=connection.recv(65536)
                        if not chunk: break
                        response+=chunk
                (out/'bootstrap_receipt.json').write_text(response.decode()); print(response.decode(),flush=True); return
            except (OSError,TimeoutError): pass
        time.sleep(2)
    raise RuntimeError('Preview bootstrap timeout')


if __name__=='__main__': main()
