import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ISAAC = Path("/home/ubuntu/isaacsim/_build/linux-x86_64/release")
sys.path.insert(0, str(ROOT.parent/"wam_nav/scripts"))
from run_render_benchmark import send, write


def launch_kit(folder, gpu, port, slot=0, threads=4):
    environment = os.environ.copy()
    gpu_uuids = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines()
    environment.update(CUDA_VISIBLE_DEVICES=gpu_uuids[gpu].strip(), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    for name in ("DISPLAY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        environment.pop(name, None)
    runtime = Path.home() / ".local/share/isaacsim-nvidia-580.105.08"
    environment.update(LD_LIBRARY_PATH=str(runtime / "usr/lib/x86_64-linux-gnu") + ":" + environment.get("LD_LIBRARY_PATH", ""),
        VK_ICD_FILENAMES=str(runtime / "nvidia-egl-icd.json"),
        __EGL_VENDOR_LIBRARY_FILENAMES=str(runtime / "usr/share/glvnd/egl_vendor.d/10_nvidia.json"),
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        PXR_WORK_THREAD_LIMIT=str(threads), OMP_WAIT_POLICY="PASSIVE",
        XDG_CACHE_HOME=f"/workspace/wam_nav_recollection/cache/gpu{gpu}_slot{slot}")
    command = [str(ISAAC / "isaac-sim.sh"), "--no-window", "--/app/extensions/excluded/0=isaacsim.robot.policy.examples",
        "--/isaac/startup/ros_bridge_extension=", "--no-ros-env", "--enable", "isaacsim.code_editor.python_server",
        "--/exts/isaacsim.code_editor.python_server/host=127.0.0.1",
        f"--/exts/isaacsim.code_editor.python_server/port={port}",
        f"--/exts/omni.services.transport.server.http/port={port + 1000}",
        "--/exts/omni.services.transport.server.http/host=127.0.0.1",
        f"--/plugins/carb.tasking.plugin/threadCount={threads}", f"--/plugins/omni.tbb.globalcontrol/maxThreadCount={threads}",
        "--/renderer/multiGpu/enabled=false", f"--/renderer/activeGpu={gpu}", "--/physics/cudaDevice=0",
        "--/ngx/enabled=true", "--/rtx/post/aa/op=0", "--/rtx-transient/dlssg/enabled=false",
        "--/app/window/width=1280", "--/app/window/height=960", "--/app/renderer/resolution/width=1280",
        "--/app/renderer/resolution/height=960", "--/app/file/ignoreUnsavedOnExit=true", "--/app/settings/persistent=false"]
    with (folder / "isaac.log").open("w") as stream:
        process = subprocess.Popen(command, cwd=ISAAC, env=environment, stdin=subprocess.DEVNULL,
            stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    write(folder / "launch.json", dict(pid=process.pid, gpu=gpu, gpu_uuid=gpu_uuids[gpu].strip(), cuda_device=0, threads=threads, port=port, slot=slot, command=command))
    return process


def run(args):
    out = args.folder/f'eval_{args.case_index}'
    out.mkdir(exist_ok=True)
    launch = out/'kit'
    launch.mkdir(exist_ok=False)
    process = launch_kit(launch, args.gpu, args.port, threads=4)
    began, full, submitted = time.monotonic(), None, False
    try:
        while True:
            if (out/'error.json').exists():
                raise RuntimeError((out/'error.json').read_text())
            if (out/'result.json').exists():
                return
            if process.poll() is not None:
                raise RuntimeError('Kit exited')
            if not submitted:
                with socket.socket() as probe:
                    probe.settimeout(.2)
                    ready = probe.connect_ex(('127.0.0.1', args.port)) == 0
                if 'isaacsim.exp.full-' in (launch/'isaac.log').read_text(errors='replace'):
                    full = full or time.monotonic()
                if ready and full and time.monotonic()-full >= 5:
                    paths = [str(ROOT), str(ROOT.parent/'wam_nav')]
                    code = ('import sys,asyncio\n' + f'sys.path[:0]={paths!r}\n' +
                        'from rgbnav.refinement_transfer_runtime import run\n' +
                        f'relative_job=asyncio.ensure_future(run({str(args.folder)!r},{args.case_index},{args.policy_port}))\n')
                    (launch/'submission.log').write_text(send(args.port, code))
                    submitted = True
            if time.monotonic()-began > 3600:
                raise TimeoutError('Station refinement Kit bound exceeded')
            time.sleep(2)
    finally:
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=20)
        except Exception:
            process.kill()
            process.wait(timeout=20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    for key in ['case-index', 'gpu', 'port', 'policy-port']:
        parser.add_argument('--'+key, type=int, required=True)
    run(parser.parse_args())
