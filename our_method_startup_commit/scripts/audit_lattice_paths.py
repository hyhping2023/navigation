"""Post-hoc reproduction of each newly planned path against its online map."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from rgbnav.evaluation import read_json,write_json
from rgbnav.robust_map import RobustMap,FootprintChecker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    args=parser.parse_args();out=args.evaluation.resolve();manifest=read_json(out/"manifest.json")
    records=[]
    for number,case in enumerate(manifest["cases"],1):
        folder=out/"policy_outputs"/f"episode_{number:03d}_{case['task']['target']['name']}"
        if not (folder/"predictions.jsonl").exists():continue
        seen=set();paths=edges=mixed=blocked=0;violations=[]
        for line in (folder/"predictions.jsonl").read_text().splitlines():
            row=json.loads(line);plan_id=row["controller_state"].get("plan_id",0)
            if not plan_id or plan_id in seen:continue
            seen.add(plan_id)
            values=np.load(folder/f"frame_{row['frame']:06d}.npz",allow_pickle=False)
            path=values["path_se2"]
            if len(path)<2:continue
            grid=RobustMap(manifest["adapter_config"])
            grid.origin=values["origin"].copy();grid.seen=values["known"].astype(np.float32)
            grid.log_odds=values["occupancy_log_odds"].copy()
            grid.uncertainty_m=float(values["pose_uncertainty_m"])
            checker=FootprintChecker(grid);paths+=1
            for index,(a,b) in enumerate(zip(path[:-1],path[1:])):
                vector=b[:2]-a[:2];angle=math.atan2(math.sin(b[2]-a[2]),math.cos(b[2]-a[2]))
                edges+=1
                if np.linalg.norm(vector)<1e-6:valid=checker.sweep(a,angle=angle)
                else:
                    direction=np.array([math.cos(a[2]),math.sin(a[2])])
                    separate=abs(angle)<1e-7 and abs(float(np.cross(direction,vector)))<1e-7
                    mixed+=int(not separate)
                    valid=separate and checker.sweep(a,distance=float(vector@direction))
                if not valid:
                    blocked+=1;violations.append({"frame":row["frame"],"plan_id":plan_id,"edge":index,"reason":checker.last_reason})
        records.append({"case":case["id"],"planned_paths_checked":paths,"edges_checked":edges,
                        "mixed_or_lateral_edges":mixed,"blocked_edges":blocked,"violations":violations})
    passed=all(r["blocked_edges"]==0 and r["mixed_or_lateral_edges"]==0 for r in records)
    result={"passed":passed,"scope":"Only newly planned edges against their actual online RGB-derived map; not a guarantee of physical safety", "episodes":records}
    write_json(out/"lattice_path_audit.json",result);print(json.dumps(result))
    if not passed:raise SystemExit(1)


if __name__=="__main__":main()
