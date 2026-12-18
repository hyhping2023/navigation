"""Summarize the frozen visual table controller across eight dev starts per task."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from reset_sweep import atomic_json

POLICY_SHA = "fa89968bb7e096a339247ecedf24f392276722f0882ee1e83eb0b7de58cff259"


def report(runs):
    fixed=runs/"table_push_policy_v5/policies/table_push.py"
    if hashlib.sha256(fixed.read_bytes()).hexdigest()!=POLICY_SHA:
        raise ValueError("reference policy source changed")
    result=dict(updated_utc=datetime.now(timezone.utc).isoformat(),subset="development",policy_sha256=POLICY_SHA,
                tasks={},finished=False)
    for task in ("U2","T4"):
        rows=[]
        for index in range(8):
            if task=="U2" and index<3:
                name=f"u2_public_push_v5_dev{index:02}"
            elif task=="T4" and index<2:
                name=f"t4_public_transfer_v5_dev{index:02}"
            else: name=f"{task}_table_transfer_v5_dev{index:02}"
            attempts=[runs/name,*sorted(runs.glob(name+"_retry*"))]
            def state(p):
                if (p/"receipt.json").is_file(): return "scored"
                if (p/"exit.code").is_file(): return "infrastructure_failure"
                return "pending"
            folder=next((p for p in attempts if state(p)=="scored"),attempts[-1])
            receipt=folder/"receipt.json"
            row=dict(case=f"{task}-dev-{index:02}",directory=folder.name,attempts=[
              dict(directory=p.name,state=state(p),exit_code=int((p/"exit.code").read_text())
                   if (p/"exit.code").exists() else None) for p in attempts])
            source=folder/"policy_source.py"
            if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest()!=POLICY_SHA:
                raise ValueError(f"mismatched policy in {name}")
            if receipt.exists():
                data=json.loads(receipt.read_text())
                if not source.is_file() and data["policy"]!="python runs/table_push_policy_v5/policies/table_push.py":
                    raise ValueError(f"unexpected policy command in {name}")
                if data["case"]!=row["case"] or data["robot_layer_sha256"]!="708d9f0cd8ff841a75649950545248393072fbb02155daa8aca857974fd63973":
                    raise ValueError(f"mismatched start or robot in {name}")
                rule=json.loads((folder/"private/contacts.json").read_text()).get("contact_rule_version")
                if rule!="physical-contact-v2": raise ValueError(f"unexpected contact rule in {name}")
                row.update(state="scored",score=data["score"],physical_id=data["physical_id"])
            elif (folder/"exit.code").exists():
                row.update(state="infrastructure_failure",exit_code=(folder/"exit.code").read_text().strip())
            else:
                row["state"]="pending"
            rows.append(row)
        scored=[r for r in rows if r["state"]=="scored"]
        reasons=Counter(r["score"]["first_failure"] for r in scored if not r["score"]["success"])
        result["tasks"][task]=dict(planned=len(rows),scored=len(scored),valid=sum(r["score"]["valid"] for r in scored),
            succeeded=sum(r["score"]["success"] for r in scored),failure_reasons=dict(reasons),cases=rows)
    result["finished"]=all(r["state"]!="pending" for t in result["tasks"].values() for r in t["cases"])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",type=Path)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    deadline=time.monotonic()+7200
    while True:
        data=report(args.runs)
        atomic_json(args.runs/"table_push_policy_v5/development-results.json",data)
        if data["finished"] or not args.watch or time.monotonic()>=deadline: break
        time.sleep(15)
