"""Frozen-model, saved-RGB answer attribution; no simulator or actuator imports."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import traceback

import numpy as np
from PIL import Image, ImageFilter
import torch
from transformers import AutoModel, AutoTokenizer
from check_vlm import tensor

LAB = Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    views = {"room": LAB / "runs/m1_stationary_20261114_v6/rgb.png",
             "table": LAB / "runs/m3_nearfield_capture_20261114_v1/rgb_first.png"}
    images = {}
    for i, (name, path) in enumerate(views.items()):
        dest = out / f"input_{i+1:02d}.png"; shutil.copy2(path, dest)
        images[name] = {"path": str(dest), "source": str(path), "sha256": sha(path)}
    questions = {"sink": '<image>\n水槽在哪里？请只根据图像，用一句简短中文回答；如果不可见，请回答“未看到水槽”。不要输出思考过程。',
                 "board": '<image>\n案板在哪里？请只根据图像，用一句简短中文回答；如果不可见，请回答“未看到案板”。不要输出思考过程。'}
    cases = [{"id": "sink_present", "view": "room", "question": questions["sink"], "kind": "natural"},
             {"id": "sink_absent", "view": "table", "question": questions["sink"], "kind": "natural"},
             {"id": "board_present", "view": "table", "question": questions["board"], "kind": "natural"},
             {"id": "board_absent", "view": "room", "question": questions["board"], "kind": "natural"}]
    previous = json.loads((LAB / "runs/m4_rgb_presence_20261115_v1/raw_judgments.json").read_text())
    for case_id, old_id in [("sink_json_replay", "view_02_query_02"), ("board_json_replay", "view_02_query_01")]:
        old = next(row for row in previous if row["case"]["case_id"] == old_id)
        cases.append({"id": case_id, "view": "room", "question": old["prompt"], "kind": "json_replay",
                      "previous_raw_response": old["response"]["raw_response"]})
    rois = {"room": {"target_tight": [0, 98, 103, 143], "target_context": [0, 68, 120, 198],
                     "control_1": [240, 68, 360, 198], "control_2": [480, 68, 600, 198], "control_3": [240, 210, 360, 340]},
            "table": {"target_tight": [292, 116, 424, 133], "target_context": [222, 111, 430, 139]}}
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "images": images, "cases": cases,
        "evaluation_ROIs_only_not_model_prompts": rois,
        "spatial_mapping": "one 448-square padded tile; 32x32 ViT patches pooled by v2 pixel shuffle to 16x16 visual tokens",
        "primary_attention_aggregation": "fixed last four language layers, all heads, prediction rows immediately before scored answer tokens",
        "retained_attention": "all 36 layers, all 32 heads, scored-token rows to 256 image keys",
        "gradient_objective": "mean teacher-forced log probability of an actual generated answer span",
        "gradient_methods": ["signed projected-visual-feature times gradient", "visual-feature gradient L2", "local positive attention times gradient on last four layers"],
        "not_implemented": ["full multimodal relevance propagation", "Integrated Gradients", "pixel gradient"],
        "occlusion": {"case": "sink_present", "regions": ["target_tight", "target_context", "control_1", "control_2", "control_3"],
            "methods": ["global_image_mean_fill", "Gaussian_blur_radius_18"], "fixed_before_inference": True,
            "compare": "fixed original answer-span log probability plus new free generation; three controls match target_context area"},
        "generation": {"max_new_tokens": 96, "do_sample": False},
        "weights_frozen": True, "training_runs": 0, "new_physics_steps": 0,
        "limits": ["Two reused development views; no search, navigation, detection benchmark or safety acceptance.",
            "Attention and local feature gradients are diagnostic; visual embeddings already contain global ViT context.",
            "Occlusion changes the input distribution and may leave indirect context; no causal guarantee.",
            "Manual ROIs are approximate and used for scoring/perturbation only, never to choose layers or generate baseline answers."]}
    write(out / "protocol.json", protocol)
    return protocol


def select_spans(text, kind):
    if kind == "json_replay":
        result = []
        for name, expression in [("presence", r'"visible"\s*:\s*(true|false|null)'),
                                 ("coordinates", r'"bbox_xyxy"\s*:\s*(\[[^\]]+\]|null)')]:
            match = re.search(expression, text)
            if match: result.append({"name": name, "start": match.start(1), "end": match.end(1), "text": match.group(1)})
        match = re.search(r'\bleft\b|\bright\b|\bcenter\b', text)
        if match: result.append({"name": "direction", "start": match.start(), "end": match.end(), "text": match.group()})
        return result
    words = ["未看到", "看不到", "未见", "没有", "不可见", "左侧", "左边", "右侧", "右边", "中间", "中央", "left", "right", "not visible"]
    matches = [(text.find(word), word) for word in words if word in text]
    if matches:
        start, word = min(matches)
        return [{"name": "decision", "start": start, "end": start+len(word), "text": word}]
    return [{"name": "full_answer_fallback", "start": 0, "end": len(text), "text": text}]


def map_metrics(weights, bbox, size=(640, 360)):
    weights = np.asarray(weights, dtype=np.float64).reshape(16, 16)
    if not np.isfinite(weights).all(): raise ValueError("nonfinite_map")
    weights = np.maximum(weights, 0)
    width, height = size; scale = min(448/width, 448/height)
    sw, sh = round(width*scale), round(height*scale); px, py = (448-sw)//2, (448-sh)//2
    x1, y1, x2, y2 = bbox; roi = [px+x1/width*sw, py+y1/height*sh, px+x2/width*sw, py+y2/height*sh]
    valid = np.zeros((16, 16)); overlap = np.zeros((16, 16))
    for r in range(16):
        for c in range(16):
            a, b, d, e = c*28, r*28, (c+1)*28, (r+1)*28
            valid[r,c] = max(0,min(d,px+sw)-max(a,px))*max(0,min(e,py+sh)-max(b,py))/784
            overlap[r,c] = max(0,min(d,roi[2])-max(a,roi[0]))*max(0,min(e,roi[3])-max(b,roi[1]))/784
    mass = float(np.sum(weights*valid)); roi_mass = float(np.sum(weights*overlap)); all_mass = float(weights.sum())
    fraction = roi_mass/mass if mass > 0 else None
    area = (x2-x1)*(y2-y1)/(width*height)
    index = np.unravel_index(np.argmax(weights*valid), weights.shape)
    peak = [(index[1]*28+14-px)/sw*width, (index[0]*28+14-py)/sh*height]
    return {"map_total_mass": all_mass, "image_content_mass": mass, "padding_mass": all_mass-mass,
        "ROI_mass_fraction_of_image_content": fraction, "ROI_area_fraction": area,
        "ROI_enrichment_over_uniform_area": fraction/area if fraction is not None else None,
        "peak_token_center_source_xy": peak if mass else None,
        "peak_center_inside_ROI": bool(mass and x1<=peak[0]<=x2 and y1<=peak[1]<=y2)}


class Analyzer:
    def __init__(self, model, tokenizer, out, report):
        self.model, self.tok, self.out, self.report = model, tokenizer, out, report
        self.device = next(model.parameters()).device

    def generate(self, image, question):
        captures = {}; original_outer = self.model.generate; original_inner = self.model.language_model.generate
        def outer(*args, **kwargs):
            captures["prompt_ids"] = kwargs["input_ids"].detach().clone()
            return original_outer(*args, **kwargs)
        def inner(*args, **kwargs):
            captures["prompt_embeds"] = kwargs["inputs_embeds"].detach().clone()
            result = original_inner(*args, **kwargs); captures["output_ids"] = result.detach().clone()
            return result
        self.model.generate = outer; self.model.language_model.generate = inner
        began = time.perf_counter()
        try:
            pixels = tensor(image).unsqueeze(0).to(self.device, dtype=torch.bfloat16)
            with torch.no_grad():
                response = self.model.chat(self.tok, pixels, question, {"max_new_tokens": 96, "do_sample": False}, num_patches_list=[1])
        finally:
            self.model.generate = original_outer; self.model.language_model.generate = original_inner
        self.report["generation_calls"] += 1
        answer_ids = captures["output_ids"][0].tolist()
        eos = self.tok.convert_tokens_to_ids(self.model.conv_template.sep.strip())
        if eos in answer_ids: answer_ids = answer_ids[:answer_ids.index(eos)]
        text = self.tok.decode(answer_ids, skip_special_tokens=False)
        if not answer_ids: raise ValueError("empty_generated_answer")
        full_decode = self.tok.decode(captures["output_ids"][0], skip_special_tokens=True).split(self.model.conv_template.sep.strip())[0].strip()
        if full_decode != response: raise ValueError("captured_tokens_do_not_match_chat_response")
        positions = torch.where(captures["prompt_ids"][0] == self.model.img_context_token_id)[0]
        if positions.numel() != 256: raise ValueError("unexpected_visual_token_count")
        record = {"response": response, "decoded_with_special_tokens": text, "answer_ids": answer_ids,
            "prompt_ids": captures["prompt_ids"][0].tolist(), "image_token_positions": positions.tolist(),
            "seconds": time.perf_counter()-began, "generation_reached_maximum_tokens": len(answer_ids)>=96,
            "captured_generation_matches_actual_chat": True}
        return record, captures["prompt_embeds"][0,positions,:].unsqueeze(0).detach(), positions

    def offsets(self, record, kind):
        text = record["decoded_with_special_tokens"]
        encoded = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] != record["answer_ids"]: raise ValueError("answer_token_offsets_not_exact_roundtrip")
        spans = select_spans(text, kind)
        for span in spans:
            span["token_indices"] = [i for i,(a,b) in enumerate(encoded["offset_mapping"]) if b>span["start"] and a<span["end"]]
            span["tokens"] = [self.tok.convert_ids_to_tokens(record["answer_ids"][i]) for i in span["token_indices"]]
            if not span["token_indices"]: raise ValueError("empty_scoring_span")
        if not spans: raise ValueError("no_scoring_spans")
        return spans

    def forward(self, record, features, spans, gradients):
        prompt_len = len(record["prompt_ids"]); ids = torch.tensor([record["prompt_ids"]+record["answer_ids"]],device=self.device)
        image_positions = torch.tensor(record["image_token_positions"],device=self.device)
        z = features.detach().clone().requires_grad_(gradients)
        embeds = self.model.language_model.get_input_embeddings()(ids).detach().clone()
        embeds[0,image_positions,:] = z[0]
        mode = torch.enable_grad() if gradients else torch.no_grad()
        with mode:
            outputs = self.model.language_model(inputs_embeds=embeds,attention_mask=torch.ones_like(ids),use_cache=False,
                output_attentions=gradients,return_dict=True)
            objectives = []
            for span in spans:
                indices = torch.tensor(span["token_indices"],device=self.device)
                q = prompt_len+indices-1
                answer = ids[0,prompt_len+indices]
                token_lp = outputs.logits[0,q,:].float().log_softmax(-1).gather(1,answer[:,None]).squeeze(1)
                score = token_lp.mean()
                row = {"span": span, "mean_log_probability": float(score.detach()),
                    "scored_token_log_probabilities": token_lp.detach().cpu().tolist(),
                    "prediction_query_positions": q.tolist()}
                maps = {}
                if gradients:
                    attention = outputs.attentions
                    if len(attention)!=36 or any(a is None for a in attention): raise ValueError("expected_eager_language_attentions_missing")
                    derivatives = torch.autograd.grad(score, (z,*attention[-4:]), retain_graph=span is not spans[-1], allow_unused=True)
                    if derivatives[0] is None or any(d is None for d in derivatives[1:]): raise ValueError("gradient_path_missing")
                    gradient = derivatives[0][0].float(); feat = z[0].detach().float()
                    signed = (feat*gradient).sum(-1)
                    all_rows = torch.stack([a[0,:,q,:][:,:,image_positions].detach().float().cpu() for a in attention])
                    primary = all_rows[-4:].mean((0,1,2))
                    weighted = torch.stack([(a[0,:,q,:][:,:,image_positions].detach().float()*d[0,:,q,:][:,:,image_positions].detach().float()).clamp_min(0).cpu()
                                            for a,d in zip(attention[-4:],derivatives[1:])]).mean((0,1,2))
                    maps = {"attention_last4":primary.numpy(),"attention_all_layers":all_rows.numpy(),
                        "attention_early12":all_rows[:12].mean((0,1,2)).numpy(),
                        "attention_middle12":all_rows[12:24].mean((0,1,2)).numpy(),
                        "attention_late12":all_rows[24:].mean((0,1,2)).numpy(),
                        "feature_gradient_L2":torch.linalg.vector_norm(gradient,dim=-1).cpu().numpy(),
                        "feature_gradient_times_input_signed":signed.cpu().numpy(),
                        "feature_gradient_times_input_positive":signed.clamp_min(0).cpu().numpy(),
                        "feature_gradient_times_input_negative":(-signed).clamp_min(0).cpu().numpy(),
                        "local_attention_times_gradient_positive":weighted.numpy()}
                    row.update(gradient_finite=bool(torch.isfinite(gradient).all()),gradient_nonzero=bool(gradient.abs().max()>0),
                        image_attention_mass_last4=float(primary.sum()),
                        first_answer_token_prediction_matches_generation=int(outputs.logits[0,prompt_len-1,:].argmax())==record["answer_ids"][0])
                objectives.append((row,maps))
        self.report["teacher_forced_forward_calls"] += 1
        if gradients: self.report["backward_objectives"] += len(spans)
        del outputs, embeds, z
        return objectives

    def features(self, image):
        with torch.no_grad():
            return self.model.extract_feature(tensor(image).unsqueeze(0).to(self.device,dtype=torch.bfloat16)).detach()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True); a = p.parse_args()
    protocol = prepare(a.output_dir); out = a.output_dir
    shutil.copy2(__file__,out/Path(__file__).name); shutil.copy2(LAB/"scripts/check_vlm.py",out/"check_vlm.py")
    report = {"status":"loading","created_utc":datetime.now(timezone.utc).isoformat(),"generation_calls":0,
        "teacher_forced_forward_calls":0,"backward_objectives":0,"cases":[],"perturbations":[],"actions_executed":0,
        "training_runs":0,"new_physics_steps":0,"CUDA_VISIBLE_DEVICES":os.environ.get("CUDA_VISIBLE_DEVICES"),
        "protocol_sha256_before_inference":sha(out/"protocol.json")}
    def save(): write(out/"attribution.json",report)
    save(); started = time.perf_counter()
    try:
        if torch.cuda.mem_get_info()[0] < 16*1024**3: raise RuntimeError("insufficient_free_GPU_memory")
        recovery = json.loads((a.model_dir/"recovery_receipt.json").read_text())
        if recovery["status"]!="recovered": raise ValueError("unverified_model")
        model = AutoModel.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True,
            torch_dtype=torch.bfloat16,use_flash_attn=False,low_cpu_mem_usage=True).eval().to("cuda:0")
        model.requires_grad_(False)
        tok = AutoTokenizer.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True)
        versions = {name:param._version for name,param in model.named_parameters()}
        report.update(model_revision=recovery["revision"],language_attention_implementation=model.config.llm_config._attn_implementation,
                      frozen_parameter_count=len(versions),all_parameters_frozen=all(not p.requires_grad for p in model.parameters()))
        indices = torch.arange(1024).reshape(1,32,32,1)
        shuffled = model.pixel_shuffle(indices,.5)[0]
        report["v2_visual_grid_orientation_check"] = all(set(shuffled[r,c,:].tolist())=={(2*r+i)*32+2*c+j for i in range(2) for j in range(2)} for r in range(16) for c in range(16))
        if not report["v2_visual_grid_orientation_check"]: raise ValueError("spatial_grid_mapping_failed")
        analyzer = Analyzer(model,tok,out,report); primary = None
        for case in protocol["cases"]:
            case_dir = out/case["id"]; case_dir.mkdir()
            image = Image.open(protocol["images"][case["view"]]["path"]).convert("RGB")
            record,features,_ = analyzer.generate(image,case["question"])
            row = {"id":case["id"],"view":case["view"],"question":case["question"],"generation":record,"objectives":[]}
            report["cases"].append(row); save()
            write(case_dir/"generation.json",row)
            spans = analyzer.offsets(record,case["kind"])
            objectives = analyzer.forward(record,features,spans,True)
            for objective,maps in objectives:
                name=objective["span"]["name"]; np.savez_compressed(case_dir/f"{name}_maps.npz",**maps)
                roi = protocol["evaluation_ROIs_only_not_model_prompts"][case["view"]]
                objective["ROI_diagnostics"] = {roi_name:{method:map_metrics(maps[method],box,image.size) for method in
                    ["attention_last4","attention_early12","attention_middle12","attention_late12","feature_gradient_L2",
                     "feature_gradient_times_input_positive","feature_gradient_times_input_negative","local_attention_times_gradient_positive"]}
                    for roi_name,box in roi.items() if roi_name.startswith("target")}
                row["objectives"].append(objective)
            if case["kind"]=="json_replay": row["exact_previous_response_reproduced"] = record["response"]==case["previous_raw_response"]
            if case["id"]=="sink_present": primary=(case,record,spans,row,image.copy())
            save(); print("ATTRIBUTION_CASE "+json.dumps({"id":case["id"],"response":record["response"],"objectives":[o["span"] for o in row["objectives"]]},ensure_ascii=False),flush=True)
            del features,objectives; torch.cuda.empty_cache()
        case,record,spans,row,image = primary
        mean_color = tuple(np.array(image).mean((0,1)).round().astype(int).tolist())
        blurred = image.filter(ImageFilter.GaussianBlur(18))
        for region in protocol["occlusion"]["regions"]:
            box=protocol["evaluation_ROIs_only_not_model_prompts"]["room"][region]
            for method in protocol["occlusion"]["methods"]:
                variant=image.copy()
                variant.paste(mean_color if method=="global_image_mean_fill" else blurred.crop(box),box)
                label=f"{region}_{method}"; path=out/f"occlusion_{label}.png"; variant.save(path)
                generation,_,_=analyzer.generate(variant,case["question"])
                features=analyzer.features(variant)
                scored=analyzer.forward(record,features,spans,False)
                item={"region":region,"method":method,"bbox_source_xyxy":box,"image_path":str(path),"image_sha256":sha(path),
                    "free_response":generation["response"],"fixed_original_answer_span_scores":[]}
                for (objective,_),baseline in zip(scored,row["objectives"]):
                    objective["delta_mean_log_probability_vs_original"]=objective["mean_log_probability"]-baseline["mean_log_probability"]
                    item["fixed_original_answer_span_scores"].append(objective)
                report["perturbations"].append(item); save()
                print("OCCLUSION "+json.dumps({"region":region,"method":method,"response":generation["response"],"scores":item["fixed_original_answer_span_scores"]},ensure_ascii=False),flush=True)
                del features,scored; torch.cuda.empty_cache()
        report.update(status="completed_diagnostic_not_recognition_acceptance",parameter_versions_unchanged=all(param._version==versions[name] for name,param in model.named_parameters()),
            no_parameter_gradients=all(param.grad is None for param in model.parameters()),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),wall_seconds=time.perf_counter()-started)
        save(); print("ATTRIBUTION_COMPLETED "+json.dumps({k:report[k] for k in ["status","generation_calls","teacher_forced_forward_calls","backward_objectives","peak_cuda_allocated_bytes","wall_seconds"]}),flush=True)
        return 0
    except BaseException:
        report.update(status="failed_diagnostic",error=traceback.format_exc(),wall_seconds=time.perf_counter()-started)
        save(); print(report["error"],flush=True); return 2


if __name__=="__main__": raise SystemExit(main())
