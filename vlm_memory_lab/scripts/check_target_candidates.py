"""Ask the actual VLM to select an image/depth candidate without coordinate regression."""
import argparse
import json
from pathlib import Path
import sys
import shutil
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.target_candidates import front_rim_candidates
from check_target_surface import request,parse_json


def select_candidate(data,ed,er,bounds,frame_id,observed_s,queue,name,out):
    candidates=front_rim_candidates(data,ed,er,bounds,frame_id=frame_id,observed_s=observed_s)
    valid=[c for c in candidates if c["measurement"]["valid"]]
    if not valid:raise ValueError("no_measured_front_rim_candidates")
    raw=out/f"{name}_original.png";Image.fromarray(data["rgb"]).save(raw)
    im=Image.fromarray(data["rgb"]);draw=ImageDraw.Draw(im)
    colors=[(255,0,0),(0,160,0),(0,80,255),(220,0,220),(0,180,180),(220,100,0),(150,50,255),(20,100,100)]
    for i,c in enumerate(valid):
        x1,y1,x2,y2=c["rgb_roi_normalized"];coords=(x1*im.width,y1*im.height,x2*im.width,y2*im.height)
        draw.rectangle(coords,outline=colors[i%len(colors)],width=3)
        draw.rectangle((coords[0],coords[1]-13,coords[0]+25,coords[1]),fill=colors[i%len(colors)])
        draw.text((coords[0]+6,coords[1]-12),c["candidate_id"],fill="white")
    overlay=out/f"{name}_candidates.png";im.save(overlay)
    ids=[c["candidate_id"] for c in valid]
    prompt=('Image-1: <image> (original current image)\nImage-2: <image> (the same image with labelled candidate rectangles)\n'
        'Select the rectangle on the FRONT RIM of the TOP metal worktable that holds the cutting board. '
        'Do not select the lower shelf, floor, legs or wall. Rectangles are image-derived candidates, not correct answers. '
        f'Available IDs are {ids}. Return only JSON {{"candidate_id":"one available ID, or unknown","reason":"one sentence"}}. '
        'Choose unknown if none identifies the requested rim. Do not invent pixel coordinates.')
    response=request(queue,name,[raw,overlay],prompt);value=parse_json(response["raw_response"])
    selected=next((c for c in valid if c["candidate_id"]==value.get("candidate_id")),None)
    record={"source_frame_id":frame_id,"observed_s":observed_s,"candidates":candidates,
        "prompt":prompt,"response":response,"parsed":value,"selected":selected}
    (out/f"{name}_selection.json").write_text(json.dumps(record,indent=2)+"\n")
    if selected is None:raise ValueError("VLM_did_not_select_supported_target_region")
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--queue-dir",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    rt=json.loads((a.runtime_dir/"runtime.json").read_text())
    ed=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["depth"]);er=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["rgb"])
    frame_id=rt["current_view_grounding"]["source_frame"]["frame_id"]
    c=next(c for c in rt["captures"] if c["depth_frame"]==[frame_id]);data=np.load(a.runtime_dir/f"rgbd_{c['step']:05d}.npz")
    record=select_candidate(data,ed,er,rt["collision_bounds_from_current_usd"],frame_id,c["time_s"],a.queue_dir,a.output_dir.name,a.output_dir)
    for path in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/target_candidates.py"]:shutil.copy2(path,a.output_dir/path.name)
    print(json.dumps({"selected":record["parsed"],"metric":record["selected"]["measurement"]},indent=2))


if __name__=="__main__":main()
