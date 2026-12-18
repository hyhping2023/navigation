"""Audit saved reset receipts and expected supports, including incomplete attempts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from reset_sweep import atomic_json,compare


def summarize(folder):
    controller=json.loads((folder/"status.json").read_text())
    runs=sorted(folder.glob("*-dev-*-r*"))
    result={"campaign":folder.name,"state":controller["state"],"planned":controller["planned"],
            "coordinator_reported_attempts":len(controller["attempts"]),"running":controller["running"],
            "completed_receipts":0,"verified_room_mesh_counts":[],"by_task":{},"groups":{},
            "limitations":["Development reset checks only","Per-task success replays, reachability and release are separate gates."]}
    groups={}
    mesh_counts=set()
    for d in runs:
        receipt=d/"receipt.json"
        if not receipt.exists(): continue
        rep=json.loads(receipt.read_text())
        m=json.loads((d/"private/manifest.json").read_text())
        if rep["physical_id"]!=m["physical_id"]: raise ValueError(f"manifest mismatch: {d}")
        if not isinstance(rep.get("classroom_mesh_count"),int) or rep["classroom_mesh_count"]<=0:
            raise ValueError("unverified classroom references")
        result["completed_receipts"]+=1
        mesh_counts.add(rep["classroom_mesh_count"])
        groups.setdefault(m["instance_id"],[]).append((rep,m,d.name))
    result["verified_room_mesh_counts"]=sorted(mesh_counts)
    for group,items in groups.items():
        task=items[0][1]["task_id"]
        aggregate=result["by_task"].setdefault(task,dict(receipts=0,complete_groups=0,groups_passing=0))
        aggregate["receipts"]+=len(items)
        if len(items)!=3: continue
        aggregate["complete_groups"]+=1
        checked=compare([r for r,m,d in items])
        mismatches=Counter()
        reset_hashes={}
        for r,m,d in items:
            measured={k:r[k] for k in ("settled_objects","settled_q","settled_door_deg","reset_supports")}
            encoded=json.dumps(measured,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
            reset_hashes[d]=hashlib.sha256(encoded).hexdigest()
            for n,obj in m["objects"].items():
                if obj["support"] not in r["reset_supports"][n]:
                    mismatches[n+" expected "+obj["support"]]+=1
        checked["missing_expected_supports"]=dict(mismatches)
        checked["measured_state_sha256"]=reset_hashes
        checked["passed_reset_checks"]=checked.get("within_reset_checks",False) and not mismatches
        aggregate["groups_passing"]+=int(checked["passed_reset_checks"])
        result["groups"][group]=checked
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=summarize(args.folder)
    if args.output: atomic_json(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k!="groups"},indent=2))
