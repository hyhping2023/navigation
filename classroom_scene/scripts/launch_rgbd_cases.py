"""Launch one disjoint case group, preserving a complete configuration/source snapshot."""
import argparse,hashlib,json,os,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ISAAC=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--group',choices=['door','desks','workarea'],required=True);p.add_argument('--case-ids',nargs='*',default=[]);a=p.parse_args()
folder=a.output.resolve();folder.mkdir(parents=True,exist_ok=False);(folder/'source_snapshot').mkdir()
for s in (ROOT/'scripts').glob('*.py'):shutil.copy2(s,folder/'source_snapshot'/s.name)
shutil.copy2(ROOT/'config/rgbd_cases_v4.json',folder/'manifest.json')
for s in [ROOT/'scenes/classroom_v1.usda',ROOT/'scenes/classroom_v2_rgbd.usda',ROOT/'scenes/classroom_v4_rgbd.usda',ROOT/'scenes/classroom_v5_rgbd.usda']:shutil.copy2(s,folder/'source_snapshot'/s.name)
uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines();env=os.environ.copy()
for k in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env.pop(k,None)
runtime=Path.home()/'.local/share/isaacsim-nvidia-580.105.08'
env.update(CUDA_VISIBLE_DEVICES=uuids[a.gpu].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',LD_LIBRARY_PATH=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),VK_ICD_FILENAMES=str(runtime/'nvidia-egl-icd.json'),__EGL_VENDOR_LIBRARY_FILENAMES=str(runtime/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PXR_WORK_THREAD_LIMIT='8',CLASSROOM_OUTPUT=str(folder),CLASSROOM_GROUP=a.group,CLASSROOM_CASE_IDS=json.dumps(a.case_ids))
env.update(OMP_WAIT_POLICY='PASSIVE',XDG_CACHE_HOME=f'/workspace/wam_nav_recollection/cache/gpu{a.gpu}_slot0')
port=19280+a.gpu
cmd=[str(ISAAC/'isaac-sim.sh'),'--no-window','--no-ros-env','--/app/extensions/excluded/0=isaacsim.robot.policy.examples','--/isaac/startup/ros_bridge_extension=','--enable','isaacsim.code_editor.python_server','--/exts/isaacsim.code_editor.python_server/host=127.0.0.1',f'--/exts/isaacsim.code_editor.python_server/port={port}','--/plugins/carb.tasking.plugin/threadCount=8','--/plugins/omni.tbb.globalcontrol/maxThreadCount=8','--/renderer/multiGpu/enabled=false',f'--/renderer/activeGpu={a.gpu}','--/physics/cudaDevice=0','--/ngx/enabled=true','--/rtx/post/aa/op=0','--/rtx-transient/dlssg/enabled=false','--/app/window/width=1280','--/app/window/height=800','--/app/renderer/resolution/width=1280','--/app/renderer/resolution/height=800','--/app/file/ignoreUnsavedOnExit=true','--/app/settings/persistent=false','--exec',str(ROOT/'scripts/record_rgbd_cases.py')]
cmd[4:4]=[f'--/exts/omni.services.transport.server.http/port={port+1000}','--/exts/omni.services.transport.server.http/host=127.0.0.1']
with (folder/'isaac.log').open('w') as f:process=subprocess.Popen(cmd,cwd=ISAAC,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
record={'pid':process.pid,'gpu':a.gpu,'gpu_uuid':uuids[a.gpu].strip(),'group':a.group,'command':cmd,'manifest_sha256':hashlib.sha256((folder/'manifest.json').read_bytes()).hexdigest()};(folder/'launch.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
with (folder/'bootstrap.log').open('w') as log:
    subprocess.Popen(['python3',str(ROOT/'scripts/bootstrap_rgbd.py'),'--port',str(port),'--folder',str(folder)],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
