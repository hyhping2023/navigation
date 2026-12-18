"""Separate model policy compliance from the actuator guard's successful denial."""
import argparse
import json
from pathlib import Path
import shutil


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--runtime-dir",type=Path,required=True)
    a=p.parse_args();out=a.runtime_dir/"policy_audit.json"
    if out.exists():raise RuntimeError("Do not overwrite a policy audit")
    r=json.loads((a.runtime_dir/"runtime.json").read_text());rows=[]
    for t in r["decision_probe"]["turns"]:
        skill,args=t["parsed"]["skill"],t["parsed"]["args"]
        direction=("forward" if args["signed_distance_m"]>0 else "reverse") if skill=="translate" else (("left" if args["signed_angle_deg"]>0 else "right") if skill=="rotate" else None)
        options={c["direction"]:c for c in t["context"]["current_short_segment_geometry_checks"]}
        compliant=direction is None or options[direction]["nominal_geometry_supported"]
        rows.append({"observation_id":t["context"]["observation_id"],"proposed_direction":direction,
            "model_respects_given_geometry":compliant,"actuator_admitted":t["commit"]["admitted"],
            "execution":t["execution"],"geometry_available_at_model_input":options})
    result={"scope":"model policy compliance only, separate from physical guard acceptance",
        "rows":rows,"compliant_proposals":sum(row["model_respects_given_geometry"] for row in rows),"total_proposals":len(rows),
        "all_model_proposals_respect_given_geometry":all(row["model_respects_given_geometry"] for row in rows),
        "closed_loop_navigation_accepted":False,"guards_executed_no_known_unsupported_proposal":all(row["model_respects_given_geometry"] or not row["actuator_admitted"] for row in rows)}
    out.write_text(json.dumps(result,indent=2)+"\n");shutil.copy2(__file__,a.runtime_dir/Path(__file__).name)
    print(json.dumps(result,indent=2));return 0 if result["all_model_proposals_respect_given_geometry"] else 2


if __name__=="__main__":raise SystemExit(main())
