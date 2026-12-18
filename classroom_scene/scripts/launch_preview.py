"""Launch an isolated headless Isaac Sim preview; run on the simulator host."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ISAAC = Path("/home/ubuntu/isaacsim/_build/linux-x86_64/release")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    snapshots = folder / "source_snapshot"
    snapshots.mkdir()
    for source in (ROOT / "scripts").glob("*.py"):
        shutil.copy2(source, snapshots / source.name)
    shutil.copy2(ROOT / "config/build_receipt.json", folder / "build_receipt.json")
    shutil.copy2(ROOT / "config/layout_v1.json", folder / "layout.json")
    shutil.copy2(ROOT / "scenes/classroom_v1.usda", folder / "scene_snapshot.usda")
    env = os.environ.copy()
    for key in ("DISPLAY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    uuids = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines()
    runtime = Path.home() / ".local/share/isaacsim-nvidia-580.105.08"
    env.update(CUDA_VISIBLE_DEVICES=uuids[args.gpu].strip(), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               LD_LIBRARY_PATH=str(runtime / "usr/lib/x86_64-linux-gnu")+":"+env.get("LD_LIBRARY_PATH", ""),
               VK_ICD_FILENAMES=str(runtime / "nvidia-egl-icd.json"),
               __EGL_VENDOR_LIBRARY_FILENAMES=str(runtime / "usr/share/glvnd/egl_vendor.d/10_nvidia.json"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PXR_WORK_THREAD_LIMIT="8",
               CLASSROOM_OUTPUT=str(folder), CLASSROOM_SCENE=str(ROOT / "scenes/classroom_v1.usda"))
    command = [str(ISAAC / "isaac-sim.sh"), "--no-window", "--no-ros-env",
               "--/app/extensions/excluded/0=isaacsim.robot.policy.examples", "--/isaac/startup/ros_bridge_extension=",
               "--/plugins/carb.tasking.plugin/threadCount=8", "--/plugins/omni.tbb.globalcontrol/maxThreadCount=8",
               "--/renderer/multiGpu/enabled=false", f"--/renderer/activeGpu={args.gpu}", "--/physics/cudaDevice=0",
               "--/ngx/enabled=true", "--/rtx/post/aa/op=0", "--/rtx-transient/dlssg/enabled=false",
               "--/app/window/width=1600", "--/app/window/height=1000",
               "--/app/renderer/resolution/width=1600", "--/app/renderer/resolution/height=1000",
               "--/app/file/ignoreUnsavedOnExit=true", "--/app/settings/persistent=false",
               "--exec", str(ROOT / "scripts/simulate_preview.py")]
    with (folder / "isaac.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ISAAC, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = {"pid": process.pid, "gpu": args.gpu, "gpu_uuid": uuids[args.gpu].strip(), "command": command}
    (folder / "launch.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
