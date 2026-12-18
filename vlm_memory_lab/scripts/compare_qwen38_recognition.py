"""Saved RGB comparison through a user-authorized local vLLM service; no motion."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request

from PIL import Image, ImageOps

LAB = Path(__file__).resolve().parents[1]


def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, obj): path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")


def parse(text):
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"): text = text[7:-3].strip()
    value = json.loads(text)
    if set(value) != {"visible", "bbox_xyxy", "evidence"}: raise ValueError("keys")
    if value["visible"] is not None and type(value["visible"]) is not bool: raise ValueError("visibility")
    box = value["bbox_xyxy"]
    if value["visible"] is True:
        if not (isinstance(box,list) and len(box)==4 and all(type(x) in [int,float] and math.isfinite(x) and 0<=x<=1 for x in box)
                and box[0]<box[2] and box[1]<box[3]): raise ValueError("bbox")
    elif box is not None: raise ValueError("absent_bbox")
    if not isinstance(value["evidence"],str): raise ValueError("evidence")
    return value


def iou(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def prepare(out):
    out.mkdir(parents=True,exist_ok=False)
    prior = LAB/"runs/m4_rgb_presence_20261115_v1"
    suite = LAB/"runs/m4_rgb_presence_suite_20261115_v1"
    old = read(prior/"raw_judgments.json"); originals = {}
    for number in [1,2]:
        dest=out/f"view_{number:02d}.png"; shutil.copy2(suite/dest.name,dest)
        padded=out/f"view_{number:02d}_letterbox448.png"
        ImageOps.pad(Image.open(dest).convert("RGB"),(448,448),method=Image.Resampling.BICUBIC).save(padded)
        originals[number] = {"raw":dest,"letterbox448":padded}
    requests=[]
    for arm in ["raw","letterbox448"]:
        for row in old:
            number=int(row["case"]["case_id"].split("_")[1]); path=originals[number][arm]
            requests.append({"id":arm+"_"+row["case"]["case_id"],"group":"json_presence",
                "arm":arm,"case_id":row["case"]["case_id"],"query":row["case"]["query"],
                "image":path.name,"image_sha256":sha(path),"original_prompt":row["prompt"],
                "transport_prompt":row["prompt"].replace("<image>\n", ""),
                "baseline_InternVL_response":row["response"]["raw_response"]})
    attribution=read(LAB/"runs/m4_sink_attribution_20261115_v1/attribution.json")
    natural={}
    for case in attribution["cases"]:
        if case["id"] not in ["sink_present","sink_absent","board_present","board_absent"]:continue
        number=2 if case["view"]=="room" else 1;path=originals[number]["raw"]
        row={"id":"natural_"+case["id"],"group":"natural","arm":"raw","image":path.name,
             "image_sha256":sha(path),"original_prompt":case["question"],
             "transport_prompt":case["question"].replace("<image>\n", ""),
             "baseline_InternVL_response":case["generation"]["response"]}
        requests.append(row);natural[case["id"]]=row
    for perturb in attribution["perturbations"]:
        dest=out/Path(perturb["image_path"]).name
        shutil.copy2(LAB/"runs/m4_sink_attribution_20261115_v1"/dest.name,dest)
        requests.append({"id":"occlusion_"+perturb["region"]+"_"+perturb["method"],"group":"occlusion",
            "arm":"raw","region":perturb["region"],"method":perturb["method"],"image":dest.name,
            "image_sha256":sha(dest),"original_prompt":natural["sink_present"]["original_prompt"],
            "transport_prompt":natural["sink_present"]["transport_prompt"],
            "baseline_InternVL_response":perturb["free_response"]})
    shutil.copy2(suite/"annotations_eval_only.json",out/"annotations_eval_only.json")
    protocol={"created_utc":datetime.now(timezone.utc).isoformat(),"model":"qwen3.8-27b-fp8",
        "scope":"Two previously used RGB views; model-and-serving-stack development comparison, not an isolated parameter-count experiment or held-out benchmark.",
        "requests":requests,"generation_count":len(requests),
        "generation":{"temperature":0,"top_p":1,"top_k":-1,"max_tokens":512,"seed":20261115,
                      "chat_template_kwargs":{"enable_thinking":False}},
        "primary_arm":"raw", "secondary_arm":"letterbox448",
        "image_processing":"raw: original bytes to Qwen native processor; letterbox448: same PIL pad as old InternVL input, then Qwen native processor. Architectures/processors still differ.",
        "transport_adapter":"Replace textual <image> placeholder with one OpenAI image_url content block at the same point; other prompt text unchanged.",
        "annotation_sha256_before_inference":sha(out/"annotations_eval_only.json"),"bbox_IoU_threshold":.5,
        "coordinate_policy":"raw arm: normalized source coordinates. Letterbox arm: normalized padded-input coordinates, reverse pad to source. Also report untransformed secondary values for convention sensitivity; never choose best convention to pass.",
        "unknown_policy":"null, invalid output and truncation are unresolved, not correct negative rejection",
        "baseline_artifacts":{"raw_sha256":sha(prior/"raw_judgments.json"),"result_sha256":sha(prior/"rgb_target_presence.json"),
                              "attribution_sha256":sha(LAB/"runs/m4_sink_attribution_20261115_v1/attribution.json")},
        "no_retries_of_model_answers":True,"actions":0,"physics_steps":0,"training_runs":0,
        "limitations":["Changing model also changes architecture, training, tokenizer, visual processing, precision and serving engine.",
                       "Two reused development views, only two positive object cases; refrigerator has no positive example.",
                       "Presence and localization are scored independently; heatmaps are not recognition ground truth.",
                       "Greedy non-thinking decoding is fixed for comparison, not claimed to be optimal Qwen sampling."]}
    write(out/"protocol.json",protocol);shutil.copy2(__file__,out/Path(__file__).name)
    return protocol


def infer(out,base):
    protocol=read(out/"protocol.json"); result_path=out/"responses.json"
    if result_path.exists():raise RuntimeError("Do not overwrite or silently retry an inference run")
    shutil.copy2(__file__,out/"inference_source.py")
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"running","rows":[],
            "protocol_sha256_before_inference":sha(out/"protocol.json"),"endpoint":base,"attempted_requests":0}
    for item in protocol["requests"]:
        path=out/item["image"]
        if sha(path)!=item["image_sha256"]:raise ValueError("input_changed")
        # Keep image placement relative to Image-1 prefix used in old prompts.
        original=item["original_prompt"];prefix,suffix=original.split("<image>",1)
        content=[]
        if prefix:content.append({"type":"text","text":prefix})
        content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode()}})
        if suffix:content.append({"type":"text","text":suffix})
        payload={"model":protocol["model"],"messages":[{"role":"user","content":content}],**protocol["generation"]}
        body=json.dumps(payload).encode(); request=urllib.request.Request(base+"/chat/completions",data=body,headers={"Content-Type":"application/json"})
        result["attempted_requests"]+=1;write(result_path,result);start=time.monotonic()
        try:
            with urllib.request.urlopen(request,timeout=300) as response: data=json.load(response)
            row={"id":item["id"],"request_sha256":hashlib.sha256(body).hexdigest(),"image_sha256":sha(path),
                 "elapsed_seconds":time.monotonic()-start,"api_response":data}
            result["rows"].append(row);write(result_path,result)
            print(json.dumps({"id":item["id"],"response":data["choices"][0]["message"].get("content"),"finish_reason":data["choices"][0]["finish_reason"]},ensure_ascii=False),flush=True)
        except Exception as exc:
            result.update(status="failed_request_no_retry",error=repr(exc),failed_id=item["id"]);write(result_path,result);raise
    result["status"]="completed";write(result_path,result)


def evaluate(out):
    protocol=read(out/"protocol.json");result=read(out/"responses.json")
    before=sha(out/"responses.json")
    if sha(out/"annotations_eval_only.json")!=protocol["annotation_sha256_before_inference"]:raise ValueError("labels_changed")
    truth=read(out/"annotations_eval_only.json");requests={r["id"]:r for r in protocol["requests"]};rows=[]
    for response in result["rows"]:
        item=requests[response["id"]];choice=response["api_response"]["choices"][0];text=choice["message"].get("content") or ""
        row={"id":item["id"],"group":item["group"],"arm":item["arm"],"response":text,
             "finish_reason":choice["finish_reason"],"elapsed_seconds":response["elapsed_seconds"]}
        if item["group"]=="json_presence":
            value=None;error=None
            try:
                clean=text.strip()
                if clean.startswith("```json") and clean.endswith("```"):clean=clean[7:-3].strip()
                value=json.loads(clean)
                parse(text)
            except Exception as exc:error=repr(exc)
            gt=truth[item["case_id"]];visible=value.get("visible") if isinstance(value,dict) else None
            box=value.get("bbox_xyxy") if isinstance(value,dict) else None;mapped=None;score=None;alternative=None
            if error is None and visible is True and gt["visible"]:
                mapped=box if item["arm"]=="raw" else [box[0],(box[1]*448-98)/252,box[2],(box[3]*448-98)/252]
                score=iou(mapped,gt["bbox_xyxy_normalized"]);alternative=iou(box,gt["bbox_xyxy_normalized"])
            row.update(case_id=item["case_id"],query=item["query"],expected=gt,parsed=value,schema_error=error,
                presence_correct=visible is gt["visible"] and choice["finish_reason"]!="length",
                canonical_source_box=mapped,bbox_IoU=score,untransformed_IoU=alternative,
                localization_passed=score is not None and score>=protocol["bbox_IoU_threshold"] and choice["finish_reason"]!="length")
        else:row["InternVL_response"]=item["baseline_InternVL_response"]
        if item["group"]=="occlusion":row.update(region=item["region"],method=item["method"])
        rows.append(row)
    summaries={}
    for arm in ["raw","letterbox448"]:
        group=[r for r in rows if r["group"]=="json_presence" and r["arm"]==arm]
        summaries[arm]={"presence_correct":sum(r["presence_correct"] for r in group),"total":len(group),
            "positive_detections":sum(r["presence_correct"] and r["expected"]["visible"] for r in group),"positive_total":2,
            "negative_rejections":sum(r["presence_correct"] and not r["expected"]["visible"] for r in group),"negative_total":4,
            "positive_localizations_passed":sum(r["localization_passed"] for r in group),
            "schema_valid":sum(r["schema_error"] is None for r in group)}
    report={"status":"completed_development_comparison_not_acceptance","raw_responses_sha256_before_scoring":before,
            "rows":rows,"summary":summaries,"completed_generations":len(rows),"actions":0,"physics_steps":0,"training_runs":0,
            "limits":protocol["limitations"]}
    write(out/"comparison.json",report);print(json.dumps(summaries,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("mode",choices=["prepare","infer","evaluate"])
    parser.add_argument("--output-dir",type=Path,required=True);parser.add_argument("--base-url",default="http://127.0.0.1:18527/v1")
    a=parser.parse_args()
    if a.mode=="prepare": print(json.dumps({"requests":prepare(a.output_dir)["generation_count"]}))
    elif a.mode=="infer":infer(a.output_dir,a.base_url)
    else:evaluate(a.output_dir)


if __name__=="__main__":main()
