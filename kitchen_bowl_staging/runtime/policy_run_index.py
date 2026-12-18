"""Index development policy receipts and pending attempts in the server's runs directory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from reset_sweep import atomic_json


def summarize(runs):
    entries = []
    for directory in sorted(runs.iterdir()):
        if not directory.is_dir() or not (directory/"worker.pid").exists():
            continue
        path=directory/"receipt.json"
        receipt=json.loads(path.read_text()) if path.exists() else {}
        policy=receipt.get("policy")
        public_log=directory/"private/policy-io.jsonl.gz"
        command=directory/"worker-command.txt"
        if ((not policy or policy=="hold_at_reset") and not public_log.exists()
            and "public" not in directory.name.lower() and not (command.exists() and "--policy" in command.read_text())):
            continue
        row={"run":directory.name,"instance":receipt.get("case"),"physical_id":receipt.get("physical_id"),
             "robot_layer_sha256":receipt.get("robot_layer_sha256"),"controller":policy,
             "exit_code":int((directory/"exit.code").read_text()) if (directory/"exit.code").exists() else None,
             "steps":receipt.get("steps_completed"),"score":receipt.get("score")}
        src=directory/"policy_source.py"
        if src.exists(): row["controller_sha256"]=hashlib.sha256(src.read_bytes()).hexdigest()
        contacts=directory/"private/contacts.json"
        if contacts.exists(): row["contact_rule"]=json.loads(contacts.read_text()).get("contact_rule_version","all-reported-points-v1")
        entries.append(row)
    return dict(generated_utc=datetime.now(timezone.utc).isoformat(),runs=entries)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("runs",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    audit=summarize(args.runs)
    atomic_json(args.output,audit)
    for row in audit["runs"]:
        score=row["score"] or {}
        print(row["run"],row["steps"],score.get("valid"),score.get("success"),score.get("first_failure"))
