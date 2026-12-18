"""Separate, predeclared 0..1000 interface check after the original 0..1 mismatch."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil

from compare_qwen38_recognition import infer, iou, parse, read, sha, write

LAB=Path(__file__).resolve().parents[1]


def prepare(out):
    main=LAB/"runs/qwen38_27b_recognition_20261115_v1"
    original=read(main/"protocol.json")
    if read(main/"responses.json")["status"]!="completed":raise RuntimeError("Original comparison must finish first")
    out.mkdir(parents=True,exist_ok=False)
    requests=[]
    for item in original["requests"]:
        if item["group"]!="json_presence" or item["arm"]!="raw":continue
        item=dict(item);item["id"]="scale1000_"+item["case_id"]
        item["source_original_prompt"]=item["original_prompt"]
        phrase="normalized 0..1 coordinates"
        if item["original_prompt"].count(phrase)!=1:raise RuntimeError("Unexpected original prompt")
        item["original_prompt"]=item["original_prompt"].replace(phrase,"normalized 0..1000 coordinates (integers; divide by 1000 to recover 0..1)")
        item["transport_prompt"]=item["original_prompt"].replace("<image>\n","")
        requests.append(item)
        dest=out/item["image"]
        if not dest.exists():shutil.copy2(main/item["image"],dest)
    shutil.copy2(main/"annotations_eval_only.json",out/"annotations_eval_only.json")
    protocol={"created_utc":datetime.now(timezone.utc).isoformat(),"model":original["model"],"requests":requests,
        "generation":original["generation"],"generation_count":6,"primary_arm":"raw",
        "original_protocol_sha256":sha(main/"protocol.json"),"original_responses_sha256":sha(main/"responses.json"),
        "annotation_sha256_before_inference":sha(out/"annotations_eval_only.json"),"bbox_IoU_threshold":.5,
        "coordinate_policy":"Require 0..1000 integer input-image coordinates. Always divide all four values by 1000. No alternative scales or selection by IoU.",
        "scope":"Interface adaptation on the same six development questions, declared after seeing original coordinate-scale failures. Does not replace original strict scores; no held-out claim.",
        "prompt_difference":"Only replace normalized 0..1 coordinates with normalized 0..1000 coordinates (integers; divide by 1000 to recover 0..1).",
        "no_retries_of_model_answers":True,"actions":0,"physics_steps":0,"training_runs":0}
    write(out/"protocol.json",protocol)
    shutil.copy2(__file__,out/"coordinate_source.py")
    print(json.dumps({"predeclared_requests":6,"path":str(out)}))


def evaluate(out):
    p=read(out/"protocol.json");r=read(out/"responses.json");truth=read(out/"annotations_eval_only.json")
    if sha(out/"annotations_eval_only.json")!=p["annotation_sha256_before_inference"]:raise RuntimeError("Changed annotations")
    rows=[];requests={x["id"]:x for x in p["requests"]}
    for response in r["rows"]:
        item=requests[response["id"]];c=response["api_response"]["choices"][0];text=c["message"].get("content") or ""
        value=None;normalized=None;error=None
        try:
            cleaned=text.strip()
            if cleaned.startswith("```json") and cleaned.endswith("```"):cleaned=cleaned[7:-3].strip()
            value=json.loads(cleaned);normalized=dict(value)
            if value.get("visible") is True:
                box=value["bbox_xyxy"]
                if not isinstance(box,list) or len(box)!=4 or not all(type(x) is int and 0<=x<=1000 for x in box):raise ValueError("Require 0..1000 integer coordinates")
                normalized["bbox_xyxy"]=[x/1000 for x in box]
            parse(json.dumps(normalized))
        except Exception as exc:error=repr(exc)
        gt=truth[item["case_id"]];visible=value.get("visible") if isinstance(value,dict) else None
        score=iou(normalized["bbox_xyxy"],gt["bbox_xyxy_normalized"]) if error is None and visible is True and gt["visible"] else None
        rows.append({"id":item["id"],"case_id":item["case_id"],"query":item["query"],"response":text,
            "parsed":value,"normalized":normalized,"schema_error":error,"expected":gt,
            "finish_reason":c["finish_reason"],"elapsed_seconds":response["elapsed_seconds"],
            "presence_correct":visible is gt["visible"] and c["finish_reason"]!="length","bbox_IoU":score,
            "localization_passed":score is not None and score>=.5 and c["finish_reason"]!="length"})
    summary={"presence_correct":sum(x["presence_correct"] for x in rows),"total":len(rows),
        "schema_valid":sum(x["schema_error"] is None for x in rows),
        "positive_localizations_passed":sum(x["localization_passed"] for x in rows),"positive_total":2}
    write(out/"comparison.json",{"status":"development_interface_adaptation_only","summary":summary,"rows":rows,
        "protocol_sha256":sha(out/"protocol.json"),"responses_sha256_before_scoring":sha(out/"responses.json"),
        "coordinate_policy":p["coordinate_policy"],"scope":p["scope"],"actions":0,"physics_steps":0,"training_runs":0})
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["prepare","infer","evaluate"])
    parser.add_argument("--output-dir",type=Path,required=True)
    a=parser.parse_args()
    if a.mode=="prepare":prepare(a.output_dir)
    elif a.mode=="infer":
        if sha(Path(__file__))!=sha(a.output_dir/"coordinate_source.py"):raise RuntimeError("Coordinate source changed")
        infer(a.output_dir,"http://127.0.0.1:18527/v1")
    else:evaluate(a.output_dir)


if __name__=="__main__":main()
