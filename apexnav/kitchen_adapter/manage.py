"""Build, launch and inspect the isolated ApexNav/L1 integration."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import shlex
import signal
from .contracts import load_config
from .evaluation import prepare,read_json,write_json,sha256,summarize
from .server import PolicyClient

ROOT=Path(__file__).resolve().parents[1]
IMAGE="navigation-apexnav:noetic-l1-v1"


def docker_mount(): return ["-v",str(ROOT)+":/workspace","-w","/workspace"]


def build(rebuild_image=False):
    image_exists=subprocess.run(["docker","image","inspect",IMAGE],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    if rebuild_image or not image_exists:
        subprocess.run(["docker","build","-t",IMAGE,"-f",str(ROOT/"kitchen_adapter/docker/Dockerfile"),
            str(ROOT/"kitchen_adapter/docker")],check=True)
    subprocess.run(["docker","run","--rm","--network","none",*docker_mount(),IMAGE,"bash","-lc",
        "source /opt/ros/noetic/setup.bash && catkin_make -j4 -l4 -DCMAKE_BUILD_TYPE=Release"],check=True)
    binary=ROOT/"devel/lib/kitchen_planner/kitchen_planner_node"
    source_hashes={str(p.relative_to(ROOT)):sha256(p) for p in sorted((ROOT/"src").rglob("*")) if p.is_file()}
    write_json(ROOT/"kitchen_adapter/outputs/build_receipt.json",{
        "image":IMAGE,"binary_sha256":sha256(binary),"source_sha256":source_hashes})


def start_planner(config_path=None):
    run=ROOT/"kitchen_adapter/run"/f"planner_{time.time_ns()}"
    run.mkdir(parents=True)
    socket_path=run/"planner.sock"
    relative=socket_path.relative_to(ROOT)
    config=Path(config_path).resolve() if config_path else ROOT/"kitchen_adapter/config/kitchen_l1.json"
    try: config_inside=Path("/workspace")/config.relative_to(ROOT)
    except ValueError: raise ValueError("Planner config must be inside the ApexNav checkout")
    # Use an explicit script rather than command interpolation for runtime config.
    launcher=run/"start.sh"
    launcher.write_text("#!/bin/bash\nset -e\nsource /opt/ros/noetic/setup.bash\nsource /workspace/devel/setup.bash\n"
        "export ROS_HOME=/tmp/apexnav_ros\nexport ROS_IP=127.0.0.1\nexport ROS_MASTER_URI=http://127.0.0.1:11311\nroscore > "+shlex.quote(str(Path('/workspace')/run.relative_to(ROOT)/'roscore.log'))+" 2>&1 &\n"
        "ros_pid=$!\ntrap 'kill \"$ros_pid\" 2>/dev/null || true' EXIT\n"
        "python3 -m kitchen_adapter.ros_worker --socket "+shlex.quote(str(Path('/workspace')/relative))+" --config "+shlex.quote(str(config_inside))+"\n")
    name="navigation-apexnav-planner-"+str(time.time_ns())
    container=subprocess.check_output(["docker","run","-d","--name",name,"--network","none",*docker_mount(),
        IMAGE,"bash",str(Path('/workspace')/launcher.relative_to(ROOT))],text=True).strip()
    record={"container":container,"name":name,"socket":str(socket_path),"run":str(run)}
    write_json(run/"launch.json",record)
    for _ in range(120):
        if socket_path.exists():
            with socket.socket(socket.AF_UNIX) as probe:
                try: probe.connect(str(socket_path))
                except OSError: pass
                else:
                    write_json(ROOT/"kitchen_adapter/run/planner.json",record)
                    return record
        state=subprocess.check_output(["docker","inspect","--format","{{.State.Running}}",container],text=True).strip()
        if state!="true":
            raise RuntimeError(subprocess.check_output(["docker","logs",container],stderr=subprocess.STDOUT,text=True)[-6000:])
        time.sleep(.5)
    subprocess.run(["docker","stop","--time","5",container],stdout=subprocess.DEVNULL,check=False)
    raise TimeoutError("Planner startup timed out; inspect docker logs "+container)


def submit(evaluation,isaac_root,port,policy_port,episode_limit=None):
    manifest=read_json(evaluation/"manifest.json")
    supervisor=Path(manifest["source_batch"])/"supervisor.json"
    if supervisor.exists() and read_json(supervisor)["phase"]!="complete":
        raise RuntimeError("Collection is still running; keep its simulator/GPU isolated until completion")
    client=PolicyClient(port=policy_port,timeout=10)
    try:
        if not client.health().get("ready"):
            raise RuntimeError("RGB policy is not ready")
    finally:
        client.close()
    payload=("import asyncio,sys\n"+f"sys.path.insert(0,{str(ROOT)!r})\n"
        "from kitchen_adapter.isaac_runtime import run_evaluation\n"
        f"apexnav_eval_task=asyncio.ensure_future(run_evaluation({str(evaluation)!r},policy_port={policy_port},limit={episode_limit!r},quit_app=True))\n")
    subprocess.run([sys.executable,str(isaac_root/"skills/isaac-sim-remote/scripts/isaacsim_send.py"),
        "--host","127.0.0.1","--port",str(port),"--context","apexnav_l1_validation",
        "--fire-and-forget","--execution-timeout","0","--timeout","30",payload],check=True)
    return {"scheduled":True,"evaluation":str(evaluation),"port":port}


def start_policy(config=None,gpu="0",port=19543):
    run=ROOT/"kitchen_adapter/run";run.mkdir(exist_ok=True)
    launch=run/"policy_launch.json"
    if launch.exists():
        previous=read_json(launch)
        stat=Path(f"/proc/{previous['pid']}/stat")
        if stat.exists() and stat.read_text().rsplit(")",1)[1].split()[0]!="Z":
            raise RuntimeError("Policy already running; use stop-policy before replacing it")
    planner=read_json(run/"planner.json")
    ready=run/"policy_ready.json";ready.unlink(missing_ok=True)
    environment=os.environ.copy();environment.update(CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE="1",PYTHONUNBUFFERED="1")
    command=[str(ROOT/".venv/bin/python"),"-m","kitchen_adapter.server","--planner-socket",planner["socket"],
        "--port",str(port),"--ready",str(ready)]
    if config: command += ["--config",str(config.resolve())]
    with (run/"policy_server.log").open("w") as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    record={"pid":process.pid,"command":command,"config":str(config or ROOT/"kitchen_adapter/config/kitchen_l1.json"),
        "ready":str(ready),"port":port,"log":str(run/"policy_server.log")}
    write_json(launch,record)
    return record


def stop_policy():
    record=read_json(ROOT/"kitchen_adapter/run/policy_launch.json")
    command=Path(f"/proc/{record['pid']}/cmdline")
    if command.exists():
        if b"kitchen_adapter.server" not in command.read_bytes().split(b"\0"):
            raise RuntimeError("Policy PID identity changed; refusing to stop")
        os.kill(record["pid"],signal.SIGTERM)
    (ROOT/"kitchen_adapter/run/policy_ready.json").unlink(missing_ok=True)
    return {"stopped_pid":record["pid"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    build_parser=commands.add_parser("build");build_parser.add_argument("--rebuild-image",action="store_true")
    start=commands.add_parser("start-planner"); start.add_argument("--config",type=Path)
    policy=commands.add_parser("start-policy");policy.add_argument("--config",type=Path)
    policy.add_argument("--gpu",default="0");policy.add_argument("--port",type=int,default=19543)
    commands.add_parser("stop-policy")
    prepare_parser=commands.add_parser("prepare-evaluation")
    prepare_parser.add_argument("--output",type=Path,required=True)
    prepare_parser.add_argument("--split",choices=["train","val","test"],default="val")
    prepare_parser.add_argument("--config",type=Path)
    prepare_parser.add_argument("--limit",type=int)
    prepare_parser.add_argument("--max-seconds",type=float,default=120.)
    run=commands.add_parser("submit-isaac")
    run.add_argument("--evaluation",type=Path,required=True)
    run.add_argument("--isaac-root",type=Path,default=Path("/home/ubuntu/isaacsim"))
    run.add_argument("--port",type=int,default=8231); run.add_argument("--policy-port",type=int,default=19543)
    run.add_argument("--episode-limit",type=int,help="Run this many remaining cases in the instance; keep the full split manifest")
    status=commands.add_parser("status"); status.add_argument("--evaluation",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="build": build(args.rebuild_image); result={"built":True,"image":IMAGE}
    elif args.command=="start-planner": result=start_planner(args.config)
    elif args.command=="start-policy": result=start_policy(args.config,args.gpu,args.port)
    elif args.command=="stop-policy": result=stop_policy()
    elif args.command=="prepare-evaluation":
        if args.limit is not None and args.limit<1: raise ValueError("Limit must be positive")
        if not 0<args.max_seconds<=120: raise ValueError("Evaluation duration must be in (0,120]")
        manifest=prepare(args.output,args.split,args.config,args.limit,args.max_seconds)
        result={"evaluation":str(args.output.resolve()),"cases":len(manifest["cases"]),"split":manifest["split"]}
    elif args.command=="submit-isaac":
        if args.episode_limit is not None and args.episode_limit<1: raise ValueError("Episode limit must be positive")
        result=submit(args.evaluation.resolve(),args.isaac_root,args.port,args.policy_port,args.episode_limit)
    else:
        summary=summarize(args.evaluation)
        result={k:v for k,v in summary.items() if k!="results"}
        result["progress"]=read_json(args.evaluation/"status.json")
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
