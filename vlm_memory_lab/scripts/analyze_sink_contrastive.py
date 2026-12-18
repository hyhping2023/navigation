"""Supplement: full-answer contrastive score, avoiding a teacher-forced existence prefix."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import numpy as np
from PIL import Image
import torch
from transformers import AutoModel, AutoTokenizer
from analyze_visual_attribution import tensor, map_metrics, write, sha


def score(model, tokenizer, prompt, positions, features, answer, gradient=False):
    eos = tokenizer.convert_tokens_to_ids(model.conv_template.sep.strip())
    suffix = tokenizer(answer, add_special_tokens=False)["input_ids"] + [eos]
    device = features.device; full = torch.tensor([prompt+suffix],device=device)
    z = features.detach().clone().requires_grad_(gradient)
    embeds = model.language_model.get_input_embeddings()(full).detach().clone()
    embeds[0,torch.tensor(positions,device=device),:] = z[0]
    with torch.enable_grad() if gradient else torch.no_grad():
        outputs = model.language_model(inputs_embeds=embeds, attention_mask=torch.ones_like(full), use_cache=False,
                                       output_attentions=False, return_dict=True)
        q = torch.arange(len(prompt)-1,len(prompt)+len(suffix)-1,device=device)
        lp = outputs.logits[0,q,:].float().log_softmax(-1).gather(1,full[0,len(prompt):,None]).squeeze(1)
        total = lp.sum()
        derivative = torch.autograd.grad(total,z)[0].detach() if gradient else None
    row = {"answer_including_termination":answer,"token_count_including_EOS":len(suffix),
           "sum_log_probability":float(total.detach()),"token_log_probabilities":lp.detach().cpu().tolist()}
    del outputs,embeds,z
    return row,derivative


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--runtime-dir",type=Path,required=True);a=p.parse_args()
    out=a.runtime_dir/"contrastive";out.mkdir(exist_ok=False)
    original=json.loads((a.runtime_dir/"attribution.json").read_text())
    protocol=json.loads((a.runtime_dir/"protocol.json").read_text())
    primary=next(c for c in original["cases"] if c["id"]=="sink_present")
    absent=next(c for c in original["cases"] if c["id"]=="sink_absent")
    positive,negative=primary["generation"]["response"],absent["generation"]["response"]
    plan={"scope":"post-hoc supplementary diagnostic, not a predeclared acceptance gate",
        "reason":"A left-token score after forcing 'the sink is...' can remain high after erasing the sink.",
        "score":"log P(complete original positive answer + EOS) minus log P(complete observed negative answer + EOS)",
        "positive":positive,"negative":negative,"calibrated_confidence":False,"generation_calls":0,
        "source_report_sha256":sha(a.runtime_dir/"attribution.json"),
        "inputs":[{"label":"original","path":protocol["images"]["room"]["path"]}]+
            [{"label":p["region"]+"_"+p["method"],"path":p["image_path"],"region":p["region"],"method":p["method"]} for p in original["perturbations"]]}
    write(out/"protocol.json",plan);shutil.copy2(__file__,out/Path(__file__).name)
    report={"status":"loading","rows":[],"teacher_forced_forward_calls":0,"backward_objectives":0,"generation_calls":0,
            "created_utc":datetime.now(timezone.utc).isoformat(),"protocol_sha256_before_computation":sha(out/"protocol.json"),
            "CUDA_VISIBLE_DEVICES":os.environ.get("CUDA_VISIBLE_DEVICES")}
    def save():write(out/"contrastive.json",report)
    save();started=time.perf_counter()
    try:
        if torch.cuda.mem_get_info()[0]<16*1024**3:raise RuntimeError("insufficient_free_GPU_memory")
        model=AutoModel.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True,
            torch_dtype=torch.bfloat16,use_flash_attn=False,low_cpu_mem_usage=True).eval().to("cuda:0")
        model.requires_grad_(False);versions={n:p._version for n,p in model.named_parameters()}
        tok=AutoTokenizer.from_pretrained(str(a.model_dir),trust_remote_code=True,local_files_only=True)
        for item in plan["inputs"]:
            image=Image.open(item["path"]).convert("RGB")
            with torch.no_grad():features=model.extract_feature(tensor(image).unsqueeze(0).to("cuda:0",dtype=torch.bfloat16)).detach()
            scored=[];derivatives=[];grad=item["label"]=="original"
            for answer in [positive,negative]:
                row,derivative=score(model,tok,primary["generation"]["prompt_ids"],primary["generation"]["image_token_positions"],features,answer,grad)
                scored.append(row);derivatives.append(derivative);report["teacher_forced_forward_calls"]+=1
                if grad:report["backward_objectives"]+=1
            margin=scored[0]["sum_log_probability"]-scored[1]["sum_log_probability"]
            row={**item,"image_sha256":sha(Path(item["path"])),"candidate_scores":scored,"positive_minus_negative_log_likelihood":margin}
            if grad:
                g=(derivatives[0]-derivatives[1])[0].float();signed=(g*features[0].float()).sum(-1)
                maps={"gradient_times_input_signed":signed.cpu().numpy(),"gradient_times_input_positive":signed.clamp_min(0).cpu().numpy(),
                      "gradient_times_input_negative":(-signed).clamp_min(0).cpu().numpy(),"gradient_L2":torch.linalg.vector_norm(g,dim=-1).cpu().numpy()}
                np.savez_compressed(out/"contrastive_maps.npz",**maps)
                row["gradient_finite_and_nonzero"]=bool(torch.isfinite(g).all() and g.abs().max()>0)
                row["ROI_diagnostics"]={name:{method:map_metrics(maps[method],box,image.size) for method in maps if not method.endswith("signed")}
                    for name,box in protocol["evaluation_ROIs_only_not_model_prompts"]["room"].items() if name.startswith("target")}
            report["rows"].append(row);save()
            print("CONTRASTIVE "+json.dumps({"label":item["label"],"margin":margin},ensure_ascii=False),flush=True)
            del features,derivatives;torch.cuda.empty_cache()
        report.update(status="completed_supplement_not_acceptance",parameter_versions_unchanged=all(p._version==versions[n] for n,p in model.named_parameters()),
            no_parameter_gradients=all(p.grad is None for p in model.parameters()),wall_seconds=time.perf_counter()-started,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        save();return 0
    except BaseException:
        report.update(status="failed_supplement",error=traceback.format_exc());save();print(report["error"],flush=True);return 2


if __name__=="__main__":raise SystemExit(main())
