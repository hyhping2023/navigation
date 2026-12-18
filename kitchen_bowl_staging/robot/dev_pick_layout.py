"""Write a separate development-only P1/P2 geometry for the fixed table-A station."""
from pathlib import Path
import json

from tasks.manifest import blocked, canonical, digest, instance, static_errors

HERE=Path(__file__).resolve().parents[1]


def make(task,index):
    original=instance(task,"dev",index)
    record=json.loads(json.dumps(original))
    record["instance_id"] += "-near-short-edge-v1"
    dock=record["dock"]
    dock["position_m"]=[2.635, .70+dock["lateral_offset_m"], 0.]
    dock["yaw_deg"]=180.
    dock["yaw_offset_deg"]=0.
    source=record["objects"]["WaterBottle_A"]["position_m"]
    source[0]=round(source[0]+.135,6)
    source[1]=round(source[1]-.04,6)
    zone=record["regions"]["blue_target"]["center_m"]
    zone[0]=round(zone[0]+.125,6)
    zone[1]=round(zone[1]+.02,6)
    assert not blocked(*dock["position_m"][:2],dock["yaw_deg"]) and not static_errors(record)
    physical={k:record[k] for k in ["dock","objects","regions","door_angle_deg"]}
    record["physical_id"]=digest(canonical(physical))
    record["development_variant"]={"name":"near-short-edge-v1","source_instance":original["instance_id"],
                                   "source_physical_id":original["physical_id"]}
    return record


if __name__=="__main__":
    out=HERE/"runs/P_near_short_edge_v1"
    out.mkdir(exist_ok=True)
    for index in (0,1):
        records=[make(t,index) for t in ("P1","P2")]
        assert records[0]["physical_id"]==records[1]["physical_id"]
        for r in records:
            (out/(r["instance_id"]+".json")).write_text(json.dumps(r,indent=2))
