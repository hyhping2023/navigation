#!/usr/bin/env python3
"""Start a dedicated loopback-only Isaac instance on the simulator host (e.g. ssh fyp)."""

import argparse
import json
import os
import socket
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-root", type=Path, default=Path("/home/ubuntu/isaacsim"))
    parser.add_argument("--port", type=int, default=8226)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError("Port is already occupied; use that instance or select a new port")
    build = args.isaac_root / "_build/linux-x86_64/release"
    environment = os.environ.copy()
    for name in ("DISPLAY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        environment.pop(name, None)
    runtime = Path.home() / ".local/share/isaacsim-nvidia-580.105.08"
    if runtime.is_dir():
        environment.update(LD_LIBRARY_PATH=str(runtime / "usr/lib/x86_64-linux-gnu"),
                           VK_ICD_FILENAMES=str(runtime / "nvidia-egl-icd.json"),
                           __EGL_VENDOR_LIBRARY_FILENAMES=str(runtime / "usr/share/glvnd/egl_vendor.d/10_nvidia.json"))
    command = [str(build / "isaac-sim.sh"), "--no-window", "--no-ros-env", "--enable", "isaacsim.code_editor.python_server",
               "--/exts/isaacsim.code_editor.python_server/host=127.0.0.1",
               f"--/exts/isaacsim.code_editor.python_server/port={args.port}",
               "--/plugins/carb.tasking.plugin/threadCount=16", "--/plugins/omni.tbb.globalcontrol/maxThreadCount=16",
               "--/ngx/enabled=true", "--/rtx/post/aa/op=0", "--/app/window/width=1920", "--/app/window/height=1080",
               "--/app/renderer/resolution/width=1920", "--/app/renderer/resolution/height=1080",
               "--/app/settings/persistent=false"]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("w") as stream:
        process = subprocess.Popen(command, cwd=build, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    record = {"pid": process.pid, "port": args.port, "host": socket.gethostname(), "log": str(args.log), "command": command}
    args.log.with_suffix(".launch.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
