"""Run on the existing simulator host: isolated output, GPU and source snapshot."""
import argparse,hashlib,json,os,re,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ISAAC=Path('/home/ubuntu/isaacsim/_build/linux-x86_64/release')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,default=0);a=p.parse_args()
    folder=a.output.resolve();folder.mkdir(parents=True,exist_ok=False);snapshot=folder/'source_snapshot';snapshot.mkdir()
    for source in list((ROOT/'scripts').glob('*.py'))+list((ROOT/'config').glob('*.json')):
        dest=snapshot/source.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    scene=ROOT/'scenes/three_room_v1.usda'
    derived=ROOT/'assets/derived/KitchenFurnishings.usda'
    frozen_derived=folder/'asset_snapshot/KitchenFurnishings.usda';frozen_derived.parent.mkdir()
    def freeze_text(source,destination,overrides=None):
        def remap(match):
            asset=match.group(1)
            if not asset or '://' in asset:return match.group(0)
            original=(source.parent/asset).resolve()
            target=(overrides or {}).get(original,original)
            return '@'+os.path.relpath(target,destination.parent)+'@' if original.is_file() else match.group(0)
        destination.write_text(re.sub(r'@([^@\r\n]*)@',remap,source.read_text()))
    freeze_text(derived,frozen_derived)
    frozen_scene=folder/'scene_snapshot.usda'
    freeze_text(scene,frozen_scene,{derived.resolve():frozen_derived.resolve()})
    uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
    env=os.environ.copy()
    for key in ['DISPLAY','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:env.pop(key,None)
    runtime=Path.home()/'.local/share/isaacsim-nvidia-580.105.08'
    env.update(CUDA_VISIBLE_DEVICES=uuids[a.gpu].strip(),CUDA_DEVICE_ORDER='PCI_BUS_ID',
        LD_LIBRARY_PATH=str(runtime/'usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH',''),
        VK_ICD_FILENAMES=str(runtime/'nvidia-egl-icd.json'),__EGL_VENDOR_LIBRARY_FILENAMES=str(runtime/'usr/share/glvnd/egl_vendor.d/10_nvidia.json'),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PXR_WORK_THREAD_LIMIT='8',
        THREE_ROOM_OUTPUT=str(folder),THREE_ROOM_SCENE=str(frozen_scene))
    command=[str(ISAAC/'isaac-sim.sh'),'--no-window','--no-ros-env','--/app/extensions/excluded/0=isaacsim.robot.policy.examples','--/isaac/startup/ros_bridge_extension=',
        '--/plugins/carb.tasking.plugin/threadCount=8','--/plugins/omni.tbb.globalcontrol/maxThreadCount=8','--/renderer/multiGpu/enabled=false',f'--/renderer/activeGpu={a.gpu}','--/physics/cudaDevice=0',
        '--/ngx/enabled=true','--/rtx/post/aa/op=0','--/rtx-transient/dlssg/enabled=false','--/app/window/width=1440','--/app/window/height=900','--/app/renderer/resolution/width=1440','--/app/renderer/resolution/height=900',
        '--/app/file/ignoreUnsavedOnExit=true','--/app/settings/persistent=false','--exec',str(ROOT/'scripts/preview_native.py')]
    with (folder/'isaac.log').open('w') as log:process=subprocess.Popen(command,cwd=ISAAC,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    receipt=dict(pid=process.pid,gpu=a.gpu,scene=str(scene),scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),frozen_scene=str(frozen_scene),frozen_scene_sha256=hashlib.sha256(frozen_scene.read_bytes()).hexdigest(),command=command)
    (folder/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))


if __name__=='__main__':main()
