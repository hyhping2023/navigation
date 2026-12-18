"""Audit local serving, fixed inputs, request binding and independently recomputed scores."""
import argparse
import base64
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request

LAB=Path(__file__).resolve().parents[1]
ROOT=LAB.parent


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def overlap(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--service-record",type=Path,required=True)
    parser.add_argument("--audit-attempt",type=int,default=1)
    a=parser.parse_args();run=a.run_dir.resolve();deployment=LAB/"runs/qwen38_27b_deployment_20261115_v1"
    if (run/"audit.json").exists():raise RuntimeError("Do not overwrite audit")
    p=read(run/"protocol.json");r=read(run/"responses.json");d=read(run/"comparison.json")
    service=read(a.service_record);inventory=read(deployment/"model_inventory.json")
    integrity=read(deployment/"model_integrity.json");upstream=read(deployment/"upstream_metadata/comparison.json")
    checks={}
    checks["protocol_unchanged_since_before_inference"]=sha(run/"protocol.json")==r["protocol_sha256_before_inference"]
    checks["raw_outputs_frozen_before_label_scoring"]=sha(run/"responses.json")==d["raw_responses_sha256_before_scoring"]
    checks["annotation_unchanged_from_old_suite"]=sha(run/"annotations_eval_only.json")==p["annotation_sha256_before_inference"]==sha(LAB/"runs/m4_rgb_presence_suite_20261115_v1/annotations_eval_only.json")
    checks["exact_26_predeclared_requests_completed_once"]=r["status"]=="completed" and r["attempted_requests"]==len(r["rows"])==len(p["requests"])==26 and [x["id"] for x in r["rows"]]==[x["id"] for x in p["requests"]]
    binding=True
    for item,response in zip(p["requests"],r["rows"]):
        path=run/item["image"];prefix,suffix=item["original_prompt"].split("<image>",1)
        content=[]
        if prefix:content.append({"type":"text","text":prefix})
        content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode()}})
        if suffix:content.append({"type":"text","text":suffix})
        body=json.dumps({"model":p["model"],"messages":[{"role":"user","content":content}],**p["generation"]}).encode()
        binding &= (sha(path)==item["image_sha256"]==response["image_sha256"] and hashlib.sha256(body).hexdigest()==response["request_sha256"]
            and response["api_response"]["model"]==p["model"])
    checks["requests_bind_one_exact_image_prompt_and_fixed_decoding"]=binding
    checks["scoring_source_matches_pre_inference_snapshot"]=sha(LAB/"scripts/compare_qwen38_recognition.py")==sha(run/"inference_source.py")
    checks["original_views_byte_identical_to_old_suite"]=all(sha(run/f"view_{i:02d}.png")==sha(LAB/f"runs/m4_rgb_presence_suite_20261115_v1/view_{i:02d}.png") for i in [1,2])
    baseline=read(LAB/"runs/m4_rgb_presence_20261115_v1/raw_judgments.json");base={x["case"]["case_id"]:x for x in baseline}
    checks["all_12_json_prompts_are_exact_original_questions"]=all(item["original_prompt"]==base[item["case_id"]]["prompt"] for item in p["requests"] if item["group"]=="json_presence")
    label=read(run/"annotations_eval_only.json");scores=True
    for row in d["rows"]:
        if row["group"]!="json_presence":continue
        gt=label[row["case_id"]];value=row["parsed"]
        visible=value.get("visible") if isinstance(value,dict) else None
        scores &= row["presence_correct"] == (visible is gt["visible"] and row["finish_reason"]!="length")
        if row["schema_error"] is None and visible is True and gt["visible"]:
            b=value["bbox_xyxy"]
            mapped=b if row["arm"]=="raw" else [b[0],(b[1]*448-98)/252,b[2],(b[3]*448-98)/252]
            measured=overlap(mapped,gt["bbox_xyxy_normalized"])
            scores &= abs(row["bbox_IoU"]-measured)<1e-12 and row["localization_passed"]==(measured>=.5 and row["finish_reason"]!="length")
    checks["presence_and_iou_independently_recomputed"]=scores
    extra=LAB/"runs/qwen38_coordinates_20261115_v1"
    ep=read(extra/"protocol.json");er=read(extra/"responses.json");ed=read(extra/"comparison.json")
    checks["separate_scale1000_protocol_frozen_before_six_new_requests"]=sha(extra/"protocol.json")==er["protocol_sha256_before_inference"]==ed["protocol_sha256"] and sha(extra/"responses.json")==ed["responses_sha256_before_scoring"] and ep["original_responses_sha256"]==sha(run/"responses.json") and er["attempted_requests"]==len(er["rows"])==6 and er["status"]=="completed"
    expected=[x for x in p["requests"] if x["group"]=="json_presence" and x["arm"]=="raw"]
    checks["scale1000_changes_only_coordinate_instruction_on_same_six_inputs"]=len(ep["requests"])==6 and all(
        x["original_prompt"]==y["original_prompt"].replace("normalized 0..1 coordinates","normalized 0..1000 coordinates (integers; divide by 1000 to recover 0..1)")
        and x["image_sha256"]==y["image_sha256"] and sha(extra/x["image"])==x["image_sha256"]
        for x,y in zip(ep["requests"],expected)) and ep["generation"]==p["generation"] and sha(extra/"annotations_eval_only.json")==p["annotation_sha256_before_inference"]
    extra_binding=True
    for item,response in zip(ep["requests"],er["rows"]):
        prefix,suffix=item["original_prompt"].split("<image>",1);content=[]
        if prefix:content.append({"type":"text","text":prefix})
        content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode((extra/item["image"]).read_bytes()).decode()}})
        if suffix:content.append({"type":"text","text":suffix})
        body=json.dumps({"model":ep["model"],"messages":[{"role":"user","content":content}],**ep["generation"]}).encode()
        extra_binding &= item["id"]==response["id"] and hashlib.sha256(body).hexdigest()==response["request_sha256"] and response["api_response"]["model"]==ep["model"]
    checks["scale1000_exact_requests_and_sources_bound"]=extra_binding and sha(extra/"inference_source.py")==sha(LAB/"scripts/compare_qwen38_recognition.py") and sha(extra/"coordinate_source.py")==sha(LAB/"scripts/validate_qwen38_coordinates.py")
    extra_scores=True
    for row in ed["rows"]:
        gt=label[row["case_id"]];value=row["parsed"];normalized=dict(value)
        if value["visible"] is True:
            normalized["bbox_xyxy"]=[v/1000 for v in value["bbox_xyxy"]]
        extra_scores &= normalized==row["normalized"] and row["presence_correct"]==(value["visible"] is gt["visible"] and row["finish_reason"]!="length")
        if value["visible"] is True and gt["visible"] and row["schema_error"] is None:
            measured=overlap(normalized["bbox_xyxy"],gt["bbox_xyxy_normalized"])
            extra_scores &= abs(row["bbox_IoU"]-measured)<1e-12 and row["localization_passed"]==(measured>=.5 and row["finish_reason"]!="length")
    checks["scale1000_scores_use_one_fixed_conversion_and_original_labels"]=extra_scores
    checks["runtime_is_host_vllm_conda_tp2_with_requested_gpu_uuids"]=service["args"][0]=="/home/data/huangyehua/miniconda3/envs/vllm/bin/python" and service["args"][service["args"].index("--tensor-parallel-size")+1]=="2" and service["environment_overrides"]["CUDA_VISIBLE_DEVICES"]=="GPU-1cd43954-ea65-e5db-2702-6b686d59f674,GPU-90b442c6-1661-0464-dfd1-c834f1a65971"
    failed_start=read(deployment/"startup_failure_attempt1.json")
    checks["failed_first_start_preserved"]=sha(deployment/"service.json")==failed_start["service_sha256"] and sha(deployment/"server.log")==failed_start["log_sha256"] and failed_start["generations"]==0
    checks["all_66_weight_shards_pass_local_crc_and_structure"]=inventory["indexed_shards"]==66 and inventory["all_headers_and_sizes_valid"] and len([x for x in integrity["files"] if x["name"].endswith(".safetensors")])==66 and all(x["passed"] for x in integrity["files"] if x["name"].endswith(".safetensors"))
    checks["three_crc_metadata_differences_match_current_official_revision"]=all(x["equal"] for x in upstream["files"])
    bad_protected=[]
    protected=read(LAB/"environment_audit_20261114.json")["protected_before_sha256"]
    for name,h in protected.items():
        if sha(ROOT/name)!=h:bad_protected.append(name)
    checks["12_protected_files_preserved"]=len(protected)==12 and not bad_protected
    prior={}
    for name,path in [("recognition",LAB/"runs/m4_rgb_presence_20261115_v1/audit.json"),
                      ("attribution",LAB/"runs/m4_sink_attribution_20261115_v1/audit_v2.json")]:
        old=read(path);bad=[name for name,h in old["artifact_sha256"].items() if sha(ROOT/name)!=h]
        prior[name]={"files":len(old["artifact_sha256"]),"mismatches":bad}
    checks["old_recognition_attribution_and_recorded_failures_preserved"]=all(not x["mismatches"] for x in prior.values())
    frozen={}
    for name,path,sub in [("depth_v17","depth_method/candidates/rgbd-v4-target-centered-v17","source"),
                          ("memory_v26","memory-bench/runs/recovery_scheduler_candidate_20261112_v3","source_snapshot")]:
        entries=read(ROOT/path/"source_sha256.json");bad=[name for name,h in entries.items() if sha(ROOT/path/sub/name)!=h]
        frozen[name]={"files":len(entries),"mismatches":bad}
    checks["485_depth_599_memory_sources_preserved"]=all(not x["mismatches"] for x in frozen.values()) and [x["files"] for x in frozen.values()]==[485,599]
    with urllib.request.urlopen(service["api_base_url"]+"/models",timeout=10) as response:models=json.load(response)
    checks["served_model_still_healthy"]=any(x["id"]==p["model"] for x in models["data"])
    gpu=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,used_memory","--format=csv,noheader"],text=True).splitlines()
    processes=subprocess.check_output(["ps","-eo","pid,ppid,args"],text=True).splitlines()[1:]
    parsed={}
    for line in processes:
        fields=line.strip().split(None,2)
        if len(fields)==3:parsed[int(fields[0])]=(int(fields[1]),fields[2])
    owned={service["pid"]}
    while True:
        added={pid for pid,(ppid,_) in parsed.items() if ppid in owned}-owned
        if not added:break
        owned.update(added)
    active_gpu=[]
    for line in gpu:
        pid,uuid,memory=[x.strip() for x in line.split(",")]
        if int(pid) in owned:active_gpu.append({"pid":int(pid),"uuid":uuid,"memory":memory})
    checks["owned_workers_use_exactly_gpu0_and_gpu1"]=set(x["uuid"] for x in active_gpu)==set(service["environment_overrides"]["CUDA_VISIBLE_DEVICES"].split(","))
    checks["no_motion_or_training_in_this_experiment"]=all(d[k]==0 for k in ["actions","physics_steps","training_runs"])
    if a.audit_attempt>1:
        failure=read(run/"audit_failure_attempt1.json")
        checks["auditor_path_error_and_first_source_preserved"]=sha(run/"audit_source/audit_qwen38_comparison.py")==failure["audit_source_sha256"]
    source=run/("audit_source" if a.audit_attempt==1 else f"audit_source_attempt{a.audit_attempt}");source.mkdir(exist_ok=False)
    for name in ["audit_qwen38_comparison.py","compare_qwen38_recognition.py","render_qwen38_comparison.py","serve_qwen38_vllm.py","render_qwen38_review.py","validate_qwen38_coordinates.py"]:
        shutil.copy2(LAB/"scripts"/name,source/name)
    artifacts={str(path.relative_to(ROOT)):sha(path) for path in sorted(run.rglob("*")) if path.is_file()}
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"development_comparison_completed_not_general_recognition_acceptance","audit_attempt":a.audit_attempt,
        "checks":checks,"all_evidence_integrity_checks_passed":all(checks.values()),"summary":d["summary"],
        "completed_generations":len(r["rows"]),"truncated_generations":[x["id"] for x in d["rows"] if x["finish_reason"]=="length"],
        "separate_interface_adaptation_generations":len(er["rows"]),"combined_generations":len(r["rows"])+len(er["rows"]),"interface_adaptation_summary":ed["summary"],
        "active_service_record":str(a.service_record),"active_service_record_sha256":sha(a.service_record),
        "old_artifact_preservation":prior,"frozen_source_preservation":frozen,"active_owned_gpu_workers":active_gpu,
        "owned_processes":[{"pid":pid,"ppid":parsed[pid][0],"args":parsed[pid][1]} for pid in sorted(owned) if pid in parsed],
        "model_list":models,"artifact_sha256":artifacts,"actions":0,"physics_steps":0,"training_runs":0,
        "recognition_accepted":False,"navigation_accepted":False,"limits":p["limitations"]}
    (run/"audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"passed":sum(checks.values()),"total":len(checks),"failed":[k for k,v in checks.items() if not v],"gpu_workers":active_gpu},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
