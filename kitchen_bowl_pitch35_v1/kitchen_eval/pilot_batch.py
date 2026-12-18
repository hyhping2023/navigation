"""Run or replay the fixed-layout, stationary pilot. Use a new directory for a new protocol."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from .catalog import ROOT, load_catalog, recorded_catalog
from .scoring import evaluate

CASES=(("C1","robot"),("B1","prep"),("E1","robot"),("D1","robot"))
SEEDS=(11,23,47)
DECISIONS=12
SECONDS=60


def episodes(phase):
    if phase=="comparison":
        return [("B1","prep","internvl",seed) for seed in SEEDS]
    if phase=="controls":
        return [("C1","robot","script",11),("B1","prep","script",11),
                ("C1","robot","hold",11),("B1","prep","hold",11)]
    return [(task,dock,"vlm",seed) for seed in SEEDS for task,dock in CASES]


def dirname(case):
    return "-".join(map(str,case))


def execute(folder,phase,gpu,selected):
    folder.mkdir(parents=True,exist_ok=True)
    for task,dock,policy,seed in episodes(phase):
        if selected and task not in selected: continue
        case=(task,dock,policy,seed)
        name=dirname(case)
        out=folder/name
        if (out/"result.json").exists(): continue
        if out.exists():
            raise RuntimeError(f"{out} is an incomplete attempt; archive it before retrying")
        # Redirect to disk so a headless run survives SSH disconnection when detached.
        controller="vlm" if policy=="internvl" else policy
        cmd=["bash",str(ROOT/"runtime/on_gpu.sh"),str(gpu),str(ROOT/"kitchen_eval/runner.py"),
             "--task",task,"--dock",dock,"--baseline",controller,"--seed",str(seed),"--decisions",str(DECISIONS),
             "--seconds",str(SECONDS),"--output",str(out)]
        if policy=="internvl": cmd+=["--endpoint","http://127.0.0.1:18780"]
        env=os.environ.copy()
        env.setdefault("BENCH_GPU_WAIT_S","90")
        with (folder/(name+".log")).open("a") as log:
            rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        if rc or not (out/"result.json").is_file():
            raise RuntimeError(f"{name}: worker exit {rc}; see {name}.log")
        print(name,flush=True)


def report(folder):
    tasks=None
    receipts=[]
    missing=[]
    for phase in ("model","comparison","controls"):
        for case in episodes(phase):
            path=folder/dirname(case)
            if not (path/"result.json").is_file():
                missing.append(path.name)
                continue
            manifest=json.loads((path/"manifest.json").read_text())
            task,dock,policy,seed=case
            controller="vlm" if policy=="internvl" else policy
            if (manifest["task"],manifest["dock_name"],manifest["baseline"],manifest["seed"])!=(task,dock,controller,seed):
                raise ValueError("Run metadata mismatch: "+path.name)
            model_name={"internvl":"OpenGVLab/InternVL3_5-4B","vlm":"Qwen-Drive-1.0-4B (VQA)"}.get(policy)
            if model_name and manifest["service"]["model"]!=model_name:
                raise ValueError("Wrong model for scheduled case: "+path.name)
            recorded=recorded_catalog({"versions": manifest["hashes"]})
            if tasks is not None and recorded!=tasks:
                raise ValueError("Pilot folder mixes different task protocols")
            tasks=recorded
            if manifest["instruction"]!=tasks[task]["instruction"]:
                raise ValueError("Task definition differs from the recorded pilot: "+path.name)
            with gzip.open(path/"episode.json.gz","rt") as f:
                replay=evaluate(tasks[task],json.load(f))["final"]
            r=json.loads((path/"result.json").read_text())
            if replay!=r["final"]: raise ValueError("Replay disagrees: "+path.name)
            actions=json.loads((path/"actions.json").read_text())
            with gzip.open(path/"physics.jsonl.gz","rt") as f:
                observations=[json.loads(line) for line in f]
            bowl_heights=[obs["bodies"]["BowlSmall"][2] for obs in observations]
            doses=[item["dose_s"] for obs in observations if obs["thermal"]
                   for item in obs["thermal"]["items"].values()]
            if len(actions)!=r["decisions"]: raise ValueError("Incomplete decisions: "+path.name)
            for a in actions:
                image=path/f"rgb-{a['step']:02d}.jpg"
                if hashlib.sha256(image.read_bytes()).hexdigest()!=a["rgb_sha256"]:
                    raise ValueError("Observation image mismatch: "+str(image))
                if controller=="vlm":
                    reply=a["reply"]
                    if (reply["rgb_sha256"]!=a["rgb_sha256"] or reply["seed"]!=a["seed"]
                        or reply["model"]!=manifest["service"]["model"] or reply["action"]!=a["action"]
                        or reply["revision"]!=manifest["service"]["revision"]
                        or a["action"] not in reply["allowed_actions"]):
                        raise ValueError("Inference provenance mismatch: "+path.name)
            receipts.append(dict(case=path.name,task=task,dock=dock,baseline=policy,seed=seed,
                success=replay["success"],met=replay["met"],total=replay["total"],
                initial=sum(v is True for v in r["initial_values"].values()),
                states=replay["states"],peak_door_deg=r["peak_door_deg"],seconds=r["elapsed_sim_s"],
                decisions=len(actions),actions=[a["action"] for a in actions],extracted=r["extracted"],
                observed_bowl_lift_cm=100*(max(bowl_heights)-bowl_heights[0]),
                max_food_heat_s=max(doses,default=None),
                model=(manifest["service"] or {}).get("model"), hashes=manifest["hashes"]))
    grouped=[]
    for task,dock,baseline in sorted({(r["task"],r["dock"],r["baseline"]) for r in receipts}):
        rows=[r for r in receipts if (r["task"],r["dock"],r["baseline"])==(task,dock,baseline)]
        grouped.append(dict(task=task,dock=dock,baseline=baseline,n=len(rows),
            success=sum(r["success"] is True for r in rows),failed=sum(r["success"] is False for r in rows),
            unknown=sum(r["success"] is None for r in rows),
            terminal_condition_counts={k:sum(r["states"][k] is True for r in rows) for k in rows[0]["states"]},
            selected_actions=dict(Counter(a for r in rows for a in r["actions"]))))
    sensitivity=None
    path=folder/"settling/B1-qwen-11"
    if (path/"result.json").is_file():
        original=folder/"B1-prep-vlm-11"
        measured=json.loads((path/"result.json").read_text())
        initial_result=json.loads((original/"result.json").read_text())["final"]
        steps=json.loads((path/"actions.json").read_text())
        original_steps=json.loads((original/"actions.json").read_text())
        ref_manifest=json.loads((original/"manifest.json").read_text())
        pair_manifest=json.loads((path/"manifest.json").read_text())
        if (pair_manifest["instruction"] != ref_manifest["instruction"] or
            pair_manifest["hashes"]["kitchen_eval/criteria.json"] != ref_manifest["hashes"]["kitchen_eval/criteria.json"]):
            raise ValueError("Settling run does not match the original B1 task")
        with gzip.open(path/"episode.json.gz","rt") as f: final=evaluate(tasks["B1"],json.load(f))["final"]
        if (final!=measured["final"] or [s["action"] for s in steps]!=[s["action"] for s in original_steps]
            or measured["at_budget"]!=initial_result):
            raise ValueError("Settling replay failed to reproduce the original decision trace or score")
        sensitivity=dict(source=original.name,seconds=measured["settle_seconds"],before=initial_result,
                         after=final,max_abs_joint_difference=max(s["reply"]["joint_difference"] for s in steps))
    return dict(seeds=SEEDS,decision_limit=DECISIONS,seconds_limit=SECONDS,missing=missing,
                replay_checked=len(receipts),groups=grouped,episodes=receipts,settling_replay=sensitivity)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("controls","model","comparison","report"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--gpu",type=int,default=6)
    parser.add_argument("--tasks",nargs="+",choices=[c[0] for c in CASES],help="Run a subset of the pilot; report always shows total coverage")
    args=parser.parse_args()
    folder=args.output.resolve()
    if args.phase!="report": execute(folder,args.phase,args.gpu,args.tasks)
    else:
        result=report(folder)
        (folder/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
        from .pilot_report import render
        rows=result["episodes"]
        catalog=recorded_catalog({"versions": rows[0]["hashes"]}) if rows else load_catalog()
        (folder/"index.html").write_text(render(result,catalog),encoding="utf-8")
        print(json.dumps(result["groups"],ensure_ascii=False,indent=2))
        if result["missing"]: print("Pending:",", ".join(result["missing"]),file=sys.stderr)


if __name__=="__main__":
    main()
