"""Launch a new frozen RGB capture plan on the existing Isaac host."""
import argparse,hashlib,json,os,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(a.plan,out/'capture_plan.json');script=out/'capture_memory_views.py';shutil.copyfile(ROOT/'scripts/capture_memory_views.py',script)
    shutil.copyfile(Path(__file__),out/'launch_memory_views.py')
    scene=ROOT/'outputs/scene_review_20261029_v3/scene_snapshot.usda'
    env=os.environ.copy()
    for k in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env.pop(k,None)
    runtime=Path.home()/'.local/share/isaacsim-nvidia-580.105.08'
    uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()[0].strip()
    env.update(CUDA_VISIBLE_DEVICES=uuid,CUDA_DEVICE_ORDER='PCI_BUS_ID',LD_LIBRARY_PATH=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),VK_ICD_FILENAMES=str(runtime/'nvidia-egl-icd.json'),__EGL_VENDOR_LIBRARY_FILENAMES=str(runtime/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PXR_WORK_THREAD_LIMIT='8',MEMORY_VIEW_OUTPUT=str(out),MEMORY_VIEW_SCENE=str(scene))
    isaac=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')
    command=[str(isaac/'isaac-sim.sh'),'--no-window','--no-ros-env','--/app/extensions/excluded/0=isaacsim.robot.policy.examples','--/isaac/startup/ros_bridge_extension=','--/plugins/carb.tasking.plugin/threadCount=8','--/plugins/omni.tbb.globalcontrol/maxThreadCount=8','--/renderer/multiGpu/enabled=false','--/renderer/activeGpu=0','--/physics/cudaDevice=0','--/app/window/width=1440','--/app/window/height=900','--/app/renderer/resolution/width=1440','--/app/renderer/resolution/height=900','--/app/file/ignoreUnsavedOnExit=true','--/app/settings/persistent=false','--exec',str(script)]
    with (out/'isaac.log').open('w') as log:process=subprocess.Popen(command,cwd=isaac,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    (out/'launch.json').write_text(json.dumps(dict(pid=process.pid,scene=str(scene),scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),command=command),indent=2)+'\n');print(process.pid)


if __name__=='__main__':main()
