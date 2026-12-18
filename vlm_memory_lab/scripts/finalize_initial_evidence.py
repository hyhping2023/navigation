"""Bind actual artifacts, preserved failures, sources and scoped validation."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/"vlm_memory_lab"
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    if a.receipt.exists():raise RuntimeError("Do not overwrite a receipt")
    summary=LAB/"runs/initial_evidence_validation_20261114"
    native_dir=LAB/"runs/m3_initial_evidence_capture_20261114_v1"
    native=read(native_dir/"runtime.json");depth=read(LAB/"runs/m3_initial_evidence_depth_20261114_v1/depth_motion.json")
    cover_dir=LAB/"runs/m3_initial_cover_20261114_v3";cover=read(cover_dir/"initial_cover.json")
    contract=read(LAB/"runs/m3_initial_cover_contract_20261114_v3/initial_cover_contract.json")
    history=read(LAB/"runs/m3_handoff_history_20261114_v1/history_ablation.json")
    occlusion=read(LAB/"runs/m3_initial_occlusion_20261114_v1/occlusion.json")
    observability=read(LAB/"runs/m3_initial_observability_20261114_v1/observability.json")
    profile=read(LAB/"runs/m3_initial_cover_profile_20261114_v1/profile.json")
    baseline=read(LAB/"environment_audit_20261114.json")["protected_before_sha256"]
    protected={name:{"expected":h,"actual":sha(ROOT/name),"unchanged":sha(ROOT/name)==h} for name,h in baseline.items()}
    frozen={}
    for label,base,manifest in [("depth_v17","depth_method/candidates/rgbd-v4-target-centered-v17/source","depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json"),
                               ("memory_v26","memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_snapshot","memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_sha256.json")]:
        entries=read(ROOT/manifest)
        bad=[name for name,h in entries.items() if not (ROOT/base/name).is_file() or sha(ROOT/base/name)!=h]
        frozen[label]={"manifest":manifest,"file_count":len(entries),"matched_count":len(entries)-len(bad),"mismatches":bad}
    (summary/"preservation.json").write_text(json.dumps({"protected":protected,"frozen":frozen},indent=2)+"\n")
    old=read(LAB/"runs/volume_sweep_validation_receipt_20261114.json")
    inherited={name:sha(LAB/name)==h for name,h in old["source_sha256"].items() if name.startswith("src/")}
    binding={}
    for current in [LAB/"scripts/check_initial_cover.py",LAB/"src/vlm_memory_lab/geometry/initial_cover.py",
                    LAB/"src/vlm_memory_lab/geometry/free_volume.py",LAB/"src/vlm_memory_lab/geometry/swept_body.py"]:
        binding[str(current.relative_to(LAB))]=sha(current)==sha(cover_dir/current.name)
    binding["configs/initial_evidence_probe_v3.json"]=sha(LAB/"configs/initial_evidence_probe_v3.json")==sha(cover_dir/"initial_evidence_probe_v3.json")
    native_binding=sha(LAB/"scripts/check_motion_runtime.py")==sha(native_dir/"check_motion_runtime.py")==native["source_sha256"]
    errors=[line for line in Path(str(native_dir)+".log").read_text().splitlines() if re.search(r"\[Error\]|\[Fatal\]|CUDA error",line)]
    attempts=[]
    for version in [1,2,3]:
        directory=LAB/f"runs/m3_initial_cover_20261114_v{version}"
        r=read(directory/"initial_cover.json")
        attempts.append({"directory":str(directory.relative_to(ROOT)),"config":r["config"],"passed":r["all_checks_passed"],
            "checks_passed":sum(r["checks"].values()),"checks_total":len(r["checks"]),"failed_checks":[k for k,v in r["checks"].items() if not v]})
    checks={"native_capture_passed":native["status"]=="passed" and all(native["checks"].values()),
        "native_source_matches_current":native_binding,"native_sdk_error_log_clear":not errors,
        "depth_motion_checks_passed":depth["all_checks_passed"],"final_condition_cover_checks_passed":cover["all_checks_passed"],
        "final_cover_sources_match_current":all(binding.values()),"final_contract_passed":contract["all_checks_passed"],
        "final_contract_source_matches_current":sha(LAB/"src/vlm_memory_lab/geometry/initial_cover.py")==sha(LAB/"runs/m3_initial_cover_contract_20261114_v3/initial_cover.py"),
        "history_ablation_passed":history["all_checks_passed"],"self_occlusion_diagnosis_passed":occlusion["all_checks_passed"],
        "both_prior_condition_failures_preserved":not attempts[0]["passed"] and not attempts[1]["passed"],
        "syntax_failure_preserved":read(LAB/"runs/m3_initial_cover_contract_20261114_v1/failure.json")["checks_executed"]==0,
        "reused_geometry_control_estimation_sources_unchanged":all(inherited.values()),
        "protected_files_unchanged":all(v["unchanged"] for v in protected.values()),
        "frozen_sources_preserved":all(not v["mismatches"] for v in frozen.values()),
        "general_motor_authority_remains_off":all(not v["motion_authorized"] for v in cover["peak_sweeps"].values()),
        "online_deadline_not_claimed":profile["online_deadline_accepted"] is False}
    snapshot=summary/"source";snapshot.mkdir(exist_ok=False)
    sources=[LAB/"README.md",LAB/"PLAN.md",LAB/"VOLUME_SWEEP_VALIDATION.md",LAB/"INITIAL_EVIDENCE_VALIDATION.md",
        LAB/"scripts/check_motion_runtime.py",LAB/"scripts/check_depth_motion.py",LAB/"scripts/check_nearfield_memory.py",
        LAB/"scripts/check_initial_cover.py",LAB/"scripts/check_initial_cover_contract.py",LAB/"scripts/check_handoff_history.py",
        LAB/"scripts/inspect_initial_observability.py",LAB/"scripts/inspect_initial_occlusion.py",LAB/"scripts/profile_initial_cover.py",
        LAB/"scripts/render_initial_evidence.py",Path(__file__).resolve(),
        LAB/"configs/nearfield_table_b_probe_v1.json",LAB/"configs/initial_evidence_capture_v1.json",
        *sorted((LAB/"configs").glob("initial_evidence_probe_v*.json")),
        *sorted((LAB/"src/vlm_memory_lab/geometry").glob("*.py")),LAB/"src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json",
        *sorted((LAB/"src/vlm_memory_lab/estimation").glob("*.py")),LAB/"src/vlm_memory_lab/estimation/V17_DEPTH_PROVENANCE.json",
        LAB/"src/vlm_memory_lab/control/segment_contract.py",LAB/"src/vlm_memory_lab/control/motion_gate.py"]
    source_hashes={}
    for source in sources:
        rel=source.relative_to(LAB);out=snapshot/rel;out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,out);source_hashes[str(rel)]=sha(source)
    artifact_paths=[summary/"preservation.json",summary/"initial_evidence_v2.png",native_dir/"runtime.json",
        LAB/"runs/m3_initial_evidence_depth_20261114_v1/depth_motion.json",
        LAB/"runs/m3_initial_cover_contract_20261114_v1/failure.json",
        LAB/"runs/m3_initial_cover_contract_20261114_v2/initial_cover_contract.json",
        LAB/"runs/m3_initial_cover_contract_20261114_v3/initial_cover_contract.json",
        LAB/"runs/m3_handoff_history_20261114_v1/history_ablation.json",
        LAB/"runs/m3_initial_observability_20261114_v1/observability.json",
        LAB/"runs/m3_initial_occlusion_20261114_v1/occlusion.json",
        LAB/"runs/m3_initial_cover_profile_20261114_v1/profile.json"]
    artifact_paths += [LAB/f"runs/m3_initial_cover_20261114_v{v}/initial_cover.json" for v in [1,2,3]]
    peak=next(s for s in cover["snapshots"] if s["index"]==cover["peak_index"])
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"passed_scoped_components" if all(checks.values()) else "failed_audit",
        "previous_receipt":"vlm_memory_lab/runs/volume_sweep_validation_receipt_20261114.json",
        "scope":"offline startup-evidence availability, self-occlusion and history handoff; no new motion authorization or VLM navigation",
        "source_snapshot":str(snapshot.relative_to(ROOT)),"source_sha256":source_hashes,"final_cover_source_binding":binding,
        "inherited_source_preservation":inherited,"protected_files":protected,"frozen_source_preservation":frozen,
        "native_capture":{"directory":str(native_dir.relative_to(ROOT)),"checks_passed":sum(native["checks"].values()),"checks_total":len(native["checks"]),
            "steps":native["completed_steps"],"sim_seconds":native["sim_seconds"],"captures":len(native["captures"]),
            "actual_forward_eval_only_m":native["segments"][0]["gt_forward_eval_only_m"],"sdk_errors":errors,
            "authority":"unchanged privileged fixed-start setup/containment; new cover was evaluated offline"},
        "depth_replay":{"checks_passed":sum(depth["checks"].values()),"checks_total":len(depth["checks"]),"evaluations":depth["evaluations"],
            "translation_fusion_promoted":False,"perturbed_heading_is_not_a_validated_pose_budget":True},
        "cover_attempts":attempts,"final_contract":{"checks_passed":sum(contract["checks"].values()),"checks_total":len(contract["checks"])},
        "history_ablation":{"checks_passed":sum(history["checks"].values()),"checks_total":len(history["checks"]),"actual_witnesses":history["measured_witnesses"]},
        "conditional_peak":{"time_s":peak["time_s"],"estimated_pose":peak["pose"],"prior_leaves":peak["prior_leaves"],"depth_leaves":peak["depth_leaves"],
            "static_initial_prior_explicit":True,"low_band_prior_m":[.02,.1],"nominal_sweep_directions_passed":list(cover["peak_sweeps"]),"motor_authority":False},
        "observability_first_supported_strip_x_m":observability["first_both_sides_supported_x_m"],
        "profile_wall_seconds":[row["wall_seconds"] for row in profile["rows"]],
        "artifact_sha256":{str(path.relative_to(ROOT)):sha(path) for path in artifact_paths},
        "this_turn":{"native_experiments":1,"explicit_steps":native["completed_steps"],"distinct_initial_conditions":1,
            "navigation_runs":0,"VLM_calls":0,"SAM_calls":0,"training_runs":0},
        "gpu_after":subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader"],text=True).splitlines(),
        "checks":checks,"all_scoped_component_checks_passed":all(checks.values()),
        "limitations":["The v3 positive result changes the declared startup evidence condition; v1/v2 remain failed.",
            "The low blind band is retained from an explicit fixed setup assumption, not observed by a rear camera or generated from the path.",
            "No-prior/current-frame-only conditions cannot prove the complete body.",
            "Complete swept geometry is offline and does not authorize motors; depth/pose/prior budgets and static lifetime are uncalibrated.",
            "Measured query cost is not ready for online control; biased gyro replay also exceeds current provisional cumulative pose budgets.",
            "No approach/arrival/retreat task, dynamic rear safety, hardware or real-time acceptance is claimed."]}
    a.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"checks":checks,"this_turn":result["this_turn"]},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
