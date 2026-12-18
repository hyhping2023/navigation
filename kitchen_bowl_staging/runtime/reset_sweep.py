"""Run three independent processes per development reset; preserve every attempt."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
import subprocess
import threading
import tempfile
import time

BENCH = Path(__file__).resolve().parents[1]
THRESHOLDS = dict(position_m=.005, orientation_deg=2., arm_deg=1., finger_m=.001, door_deg=2.)


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,prefix=path.name+".",delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    os.replace(temp,path)


def orientation_error(a, b):
    norm = math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    return math.degrees(2*math.acos(min(1.,abs(sum(x*y for x,y in zip(a,b)))/norm)))


def compare(receipts):
    if len(receipts) != 3:
        return {"complete": False, "reason": "missing reset receipts"}
    maxima = dict.fromkeys(THRESHOLDS, 0.)
    reasons = set()
    for r in receipts:
        reasons.update(r["reset_violations"])
        if not r["camera"]["nonempty"]: reasons.add("empty observation")
        if not r["reset_contact_capabilities"]["support_contacts"]: reasons.add("missing loaded support telemetry")
    for a,b in combinations(receipts,2):
        if (a["physical_id"],a["robot_layer_sha256"],a["requested_home"]) != (b["physical_id"],b["robot_layer_sha256"],b["requested_home"]):
            raise ValueError("mismatched reset inputs")
        def update(key,value):
            maxima[key] = max(maxima[key],value)
        for name, obj in a["settled_objects"].items():
            other=b["settled_objects"][name]
            update("position_m", math.dist(obj["position_m"],other["position_m"]))
            update("orientation_deg", orientation_error(obj["orientation_xyzw"],other["orientation_xyzw"]))
            if set(a["reset_supports"][name]) != set(b["reset_supports"][name]):
                reasons.add("support changed: "+name)
        dq=[abs(x-y) for x,y in zip(a["settled_q"],b["settled_q"],strict=True)]
        update("arm_deg",math.degrees(max(dq[:14])))
        update("finger_m",max(dq[14:]))
        update("door_deg",abs(a["settled_door_deg"]-b["settled_door_deg"]))
        for field in ("K_fx_fy_cx_cy","depth_to_rgb_optical","usd_camera_to_world_row"):
            if a["camera"][field]!=b["camera"][field]: reasons.add("camera calibration changed")
    reasons.update(k+" above tolerance" for k,v in maxima.items() if v>THRESHOLDS[k])
    return dict(complete=True, within_reset_checks=not reasons, max_pairwise= maxima, reasons=sorted(reasons))


def snapshot(dst,home):
    project=dst/"kitchen_benchmark"
    project.mkdir(parents=True)
    for n in ("kitchen_design_v1","classroom_scene","generated","legacy_navigation","exports"):
        (dst/n).symlink_to(BENCH.parent/n,target_is_directory=True)
    for n in ("runtime","tasks","scoring"):
        shutil.copytree(BENCH/n,project/n,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    (project/"robot").mkdir()
    for n in ("asset.json","l1_sdk_resolved.urdf","l1_bimanual.usda"):
        shutil.copy2(BENCH/"robot"/n,project/"robot"/n)
    pads=BENCH/"robot/pad_calibration.json"
    if pads.is_file(): shutil.copy2(pads, project/"robot"/pads.name)
    shutil.copy2(home,project/"robot/home.json")
    files={str(f.relative_to(project)):hashlib.sha256(f.read_bytes()).hexdigest()
           for f in sorted(project.rglob("*")) if f.is_file()}
    atomic_json(dst/"sha256.json",files)
    return project


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--home",type=Path,required=True)
    parser.add_argument("--tasks",nargs="+",required=True)
    parser.add_argument("--gpus",type=int,nargs="+",required=True)
    args=parser.parse_args()
    if not set(args.gpus)<={0,1,3,4,5,6} or len(set(args.gpus))!=len(args.gpus):
        parser.error("eligible GPU numbers must each occur once")
    if len(set(args.tasks))!=len(args.tasks):
        parser.error("duplicate tasks")
    out=args.output.resolve()
    out.mkdir(exist_ok=False,parents=True)
    project=snapshot(out/"snapshot",args.home)
    jobs=Queue()
    for i in range(3):
        for task in args.tasks:
            for repeat in range(3): jobs.put((task,i,repeat))
    lock=threading.Lock()
    card_source=project/"tasks/cards.py"
    import runpy
    cards=runpy.run_path(str(card_source))["CARDS"]
    if set(args.tasks)-set(cards):
        parser.error("unrecognized task")
    excluded={t:"outside this development sweep" for t in cards if t not in args.tasks}
    status=dict(robot_layer_sha256=hashlib.sha256((project/"robot/l1_bimanual.usda").read_bytes()).hexdigest(), protocol="development-reset-repeatability", thresholds=THRESHOLDS, planned=jobs.qsize(),
                attempts=[],running={},groups={},withheld=excluded,state="running",coordinator_pid=os.getpid())
    path=out/"status.json"
    atomic_json(path,status)
    def worker(gpu):
        while True:
            try: task,i,repeat=jobs.get_nowait()
            except Empty: return
            group=f"{task}-dev-{i:02}"
            case=f"{group}-r{repeat+1}"
            case_dir=out/case
            case_dir.mkdir()
            cmd=["bash",str(BENCH/"runtime/on_gpu.sh"),str(gpu),str(project/"runtime/episode.py"),
                 "--task",task,"--index",str(i),"--output",str(case_dir),"--steps","1","--rgbd",
                 "--evidence","--home",str(project/"robot/home.json")]
            with lock:
                status["running"][gpu]=case
                atomic_json(path,status)
            reason=None
            rc=None
            for retry in range(12):
                logfile=case_dir/f"worker_{retry:02}.log"
                if shutil.disk_usage(out).free < 8*1024**3:
                    reason="disk reserve reached"
                    break
                with logfile.open("w") as log:
                    try:
                        rc=subprocess.run(cmd,cwd=BENCH,stdout=log,stderr=subprocess.STDOUT,timeout=300).returncode
                    except subprocess.TimeoutExpired:
                        reason="worker timeout"
                        break
                if rc!=2 or not ("busy:" in logfile.read_text(errors="replace") or
                                  "already owns GPU" in logfile.read_text(errors="replace")):
                    break
                time.sleep(15)
            with lock:
                status["running"].pop(gpu,None)
                status["attempts"].append(dict(case=case,gpu=gpu,code=rc,reason=reason,
                                              receipt=(case_dir/"receipt.json").is_file()))
                completed=[out/f"{group}-r{x}"/"receipt.json" for x in (1,2,3)]
                if len([row for row in status["attempts"] if row["case"].startswith(group+"-r")])==3:
                    status["groups"][group]=compare([json.loads(p.read_text()) for p in completed if p.exists()])
                atomic_json(path,status)
    try:
        with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
            list(pool.map(worker,args.gpus))
        status["state"]="finished"
    except BaseException as exc:
        status["state"]="interrupted"
        status["error"]=str(exc)
        raise
    finally:
        atomic_json(path,status)
        from audit_resets import summarize
        atomic_json(out/"reset-audit.json",summarize(out))


if __name__=="__main__":
    main()
