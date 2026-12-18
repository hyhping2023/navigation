"""Obtain a semantic RGB region from the actual VLM, then measure native depth."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.target_surface import measure_front_edge


def parse_json(raw):
    raw=raw.strip()
    if raw.startswith("```json") and raw.endswith("```"):raw=raw[7:-3].strip()
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result:raise ValueError("duplicate_key")
            result[k]=v
        return result
    return json.loads(raw,object_pairs_hook=unique)


def request(queue,name,image_paths,prompt,timeout=120):
    path=queue/f"request_{name}.json";response=queue/f"response_{name}.json"
    if path.exists() or response.exists():raise RuntimeError("request_name_already_used")
    payload={"request_id":name,"image_paths":[str(p) for p in image_paths],"prompt":prompt}
    temporary=path.with_suffix(".tmp");temporary.write_text(json.dumps(payload,indent=2)+"\n");temporary.replace(path)
    start=time.perf_counter()
    while not response.exists():
        if time.perf_counter()-start>timeout:raise RuntimeError("model_response_timeout")
        time.sleep(.05)
    result=json.loads(response.read_text())
    if result["request_id"]!=name or result["request_sha256"]!=hashlib.sha256(path.read_bytes()).hexdigest() or result["status"]!="completed":
        raise ValueError("invalid_worker_response")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--queue-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    rt=json.loads((a.runtime_dir/"runtime.json").read_text())
    current=next(c for c in rt["captures"] if c["depth_frame"]==[21]);data=np.load(a.runtime_dir/f"rgbd_{current['step']:05d}.npz")
    image=a.output_dir/"rgb_frame_021.png";Image.fromarray(data["rgb"]).save(image)
    prompt=('Image-1: <image>\nLocate the visible FRONT EDGE of the metal worktable holding the cutting board. '
        'Return only JSON: {"visible":true or false,"front_edge_roi_xyxy":[x1,y1,x2,y2],"reason":"one sentence"}. '
        'Coordinates are normalized 0..1 in the given image. The rectangle should span a long central part of the thin front rim, '
        'excluding the tabletop objects, floor and lower shelf. If the edge is not identifiable return visible=false. Do not infer distances or hidden geometry.')
    response=request(a.queue_dir,"target_edge",[image],prompt);value=parse_json(response["raw_response"])
    result={"scope":"VLM-proposed semantic front-edge region and measured depth, not target identity/arrival acceptance",
        "prompt":prompt,"model_response":response,"parsed":value,"measurements":[],"checks":{},"model_calls":1,"actions_executed":0}
    if value.get("visible") is True:
        roi=value["front_edge_roi_xyxy"]
        ed=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["depth"])
        er=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["rgb"])
        for frame_id in [12,21]:
            c=next(c for c in rt["captures"] if c["depth_frame"]==[frame_id]);f=np.load(a.runtime_dir/f"rgbd_{c['step']:05d}.npz")
            m=measure_front_edge(f["depth_optical_z_m"],f["depth_K"],f["rgb_K"],ed,er,f["rgb"].shape,roi,
                rt["collision_bounds_from_current_usd"],frame_id=frame_id,observed_s=c["time_s"])
            result["measurements"].append(m)
        overlay=Image.open(image);draw=ImageDraw.Draw(overlay);draw.rectangle([roi[0]*640,roi[1]*360,roi[2]*640,roi[3]*360],outline="red",width=3);overlay.save(a.output_dir/"target_region.png")
    result["checks"]={"VLM_provided_visible_front_edge_region":value.get("visible") is True,
        "both_real_depth_frames_support_metric":len(result["measurements"])==2 and all(m["valid"] for m in result["measurements"]),
        "metric_never_claims_calibration_or_arrival":all(not m["calibrated_error_bound"] and not m["arrival_verified"] for m in result["measurements"])}
    result["all_checks_passed"]=all(result["checks"].values())
    (a.output_dir/"target_surface.json").write_text(json.dumps(result,indent=2)+"\n")
    for source in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/target_surface.py"]:shutil.copy2(source,a.output_dir/source.name)
    print(json.dumps(result,indent=2));return 0 if result["all_checks_passed"] else 2


if __name__=="__main__":raise SystemExit(main())
