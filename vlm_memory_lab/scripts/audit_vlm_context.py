"""Check proposal-input causality separately from a model's JSON compliance."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-dir",type=Path,required=True)
    a=p.parse_args();out=a.run_dir/"input_audit.json"
    if out.exists():raise RuntimeError("Do not overwrite an input audit")
    r=json.loads((a.run_dir/"vlm_context.json").read_text());rows=[]
    for probe in r["probes"]:
        c=probe["context"];now=c["query_time_s"];pose=c["pose_consistency"];last=pose.get("last_observed_s")
        checks={"images_not_from_future":all(im["observed_s"]<=now for im in probe["images"]),
            "pose_evidence_not_from_future":last is not None and last<=now,
            "consistent_pose_not_stale":not pose["consistent"] or (last is not None and 0<=now-last<=.15+1e-8),
            "model_never_executed_actions":r["actions_executed"]==0}
        rows.append({"name":probe["name"],"checks":checks,"passed":all(checks.values())})
    result={"scope":"independent input chronology and freshness audit","probes":rows,"all_checks_passed":len(rows)==4 and all(x["passed"] for x in rows)}
    out.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
    return 0 if result["all_checks_passed"] else 2


if __name__=="__main__":raise SystemExit(main())
