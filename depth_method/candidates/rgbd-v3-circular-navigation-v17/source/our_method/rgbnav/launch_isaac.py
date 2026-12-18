"""Start a dedicated fyp Isaac instance after the active data collection completes."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
from .contracts import load_config
from .evaluation import read_json,write_json
from .rendering import render_settings


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-root",type=Path,default=Path(os.environ.get("ISAAC_SIM_DIR",str(Path.home()/"isaacsim"))))
    parser.add_argument("--port",type=int,default=8231)
    parser.add_argument("--log",type=Path,required=True)
    parser.add_argument("--config",type=Path)
    args=parser.parse_args()
    config = load_config(args.config)
    rendering = render_settings(config)
    batch=Path(config["dataset"]["batch"])
    status=read_json(batch/"supervisor.json")
    if status["phase"]!="complete":
        raise RuntimeError("Data collection has priority; wait for its supervisor phase=complete")
    if args.port==status["port"]:
        raise ValueError("Use a dedicated port, separate from the recording instance")
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1",args.port))==0: raise RuntimeError("Isaac port already occupied")
    build=args.isaac_root/"_build/linux-x86_64/release"
    environment=os.environ.copy()
    for name in ("DISPLAY","HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy"):
        environment.pop(name,None)
    runtime=Path.home()/".local/share/isaacsim-nvidia-580.105.08"
    if runtime.is_dir():
        environment.update(LD_LIBRARY_PATH=str(runtime/"usr/lib/x86_64-linux-gnu"),
            VK_ICD_FILENAMES=str(runtime/"nvidia-egl-icd.json"),
            __EGL_VENDOR_LIBRARY_FILENAMES=str(runtime/"usr/share/glvnd/egl_vendor.d/10_nvidia.json"))
    command=[str(build/"isaac-sim.sh"),"--no-window","--no-ros-env","--enable","isaacsim.code_editor.python_server",
        "--/exts/isaacsim.code_editor.python_server/host=127.0.0.1",
        f"--/exts/isaacsim.code_editor.python_server/port={args.port}",
        "--/plugins/carb.tasking.plugin/threadCount=16","--/plugins/omni.tbb.globalcontrol/maxThreadCount=16",
        "--/ngx/enabled=true","--/rtx/post/aa/op=0",
        f"--/app/window/width={rendering['width']}", f"--/app/window/height={rendering['height']}",
        f"--/app/renderer/resolution/width={rendering['width']}", f"--/app/renderer/resolution/height={rendering['height']}",
        "--/app/file/ignoreUnsavedOnExit=true","--/app/settings/persistent=false"]
    if config.get('lidar',{}).get('backend')=='rtx':
        command += ['--/renderer/raytracingMotion/enabled=true','--/renderer/multiGpu/enabled=false']
    args.log.parent.mkdir(parents=True,exist_ok=True)
    with args.log.open("w") as stream:
        process=subprocess.Popen(command,cwd=build,env=environment,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    record={"pid":process.pid,"port":args.port,"host":socket.gethostname(),"log":str(args.log),"command":command,
            "rendering":rendering}
    write_json(args.log.with_suffix(".launch.json"),record)
    print(json.dumps(record,indent=2))


if __name__=="__main__": main()
