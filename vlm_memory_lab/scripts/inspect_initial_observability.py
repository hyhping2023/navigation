"""Measure source-attached front low-body volume visibility without world GT."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.free_volume import FreeVolumeMemory,box_vertices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    r=json.loads((a.runtime_dir/"runtime.json").read_text())
    c=next(c for c in r["captures"] if c["step"]==120)
    path=a.runtime_dir/"rgbd_00120.npz";f=np.load(path)
    memory=FreeVolumeMemory("observability_probe",f["depth_K"],optical_to_base(r["camera_opengl_to_base_row_matrices"]["depth"]))
    memory.add(f["depth_optical_z_m"],[0,0,0],c["time_s"],c["depth_frame"][0],anchor_id=memory.anchor_id,tracking_valid=True)
    rows=[]
    for x in np.arange(.29,.381,.005):
        row={"x_center_m":float(x),"proofs":[]}
        for y in [-.266,.266]:
            v=box_vertices([x-.001,y-.002,.06],[x+.001,y+.002,.24])
            row["proofs"].append(memory.prove(v,c["time_s"],horizon_s=.5,anchor_id=memory.anchor_id,static_scene=True,query_origin_xy=[0,0]))
        row["both_sides_supported"]=all(p["geometry_supported"] for p in row["proofs"])
        rows.append(row)
    result={"scope":"one actual initial depth frame, 2 by 4 mm strips over low-body height; not whole-robot clearance",
        "input_frame":str(path),"input_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"source_time_s":c["time_s"],
        "source_frame_id":c["depth_frame"][0],"height_interval_m":[.06,.24],"query_horizon_s":.5,
        "first_both_sides_supported_x_m":next((r["x_center_m"] for r in rows if r["both_sides_supported"]),None),"rows":rows,
        "world_pose_used":False,"motion_authorized":False}
    (a.output_dir/"observability.json").write_text(json.dumps(result,indent=2)+"\n")
    shutil.copy2(Path(__file__),a.output_dir/Path(__file__).name)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2))


if __name__=="__main__":main()
