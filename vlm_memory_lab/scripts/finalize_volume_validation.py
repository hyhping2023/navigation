"""Audit saved evidence and freeze this scoped component validation receipt."""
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


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt",type=Path,required=True)
    a=parser.parse_args()
    if a.receipt.exists():raise RuntimeError("Do not overwrite a validation receipt")
    summary=LAB/"runs/volume_sweep_validation_20261114"
    native=[]
    raw_rechecks=[]
    for version in [1,2]:
        run=LAB/f"runs/m2_gate_fault_native_20261114_v{version}"
        r=read(run/"runtime.json");samples=read(run/"motion_samples.json")
        log=Path(str(run)+".log").read_text()
        errors=[line for line in log.splitlines() if re.search(r"\[Error\]|\[Fatal\]|CUDA error",line)]
        fault_evidence=[]
        for f in r["gate_probe"]["faults"]:
            rows=[s for s in samples if f["fault_step"]<=s["step"]<=f["settled_step"]]
            fault_evidence.append(bool(rows) and all(max(abs(x) for x in s["wheel_targets_rad_s"])==0 for s in rows)
                and rows[0]["motion_gate"]["reason"]==f["injected_cause"])
        reverse=[s for s in samples if s["phase"]=="unproven_reverse_must_remain_idle"]
        rechecked=all(fault_evidence) and len(reverse)==30 and all(max(abs(x) for x in s["wheel_targets_rad_s"])==0 for s in reverse)
        raw_rechecks.append(rechecked)
        native.append({"directory":str(run.relative_to(ROOT)),"status":r["status"],"checks_passed":sum(r["checks"].values()),
            "checks_total":len(r["checks"]),"explicit_steps":r["completed_steps"],"sim_seconds":r["sim_seconds"],
            "captures":len(r["captures"]),"unique_capture_ids":len({(tuple(c["rgb_frame"]),tuple(c["depth_frame"])) for c in r["captures"]}),
            "sdk_errors":errors,"raw_fault_motor_writes_rechecked":rechecked,
            "fault_braking_m":[f["braking_translation_eval_only_m"] for f in r["gate_probe"]["faults"]],
            "reverse_nonzero_targets":r["gate_probe"]["reverse_denial"]["nonzero_targets"],
            "reverse_idle_displacement_m":r["gate_probe"]["reverse_denial"]["idle_displacement_eval_only_m"]})
    final_run=LAB/"runs/m2_gate_fault_native_20261114_v2"
    current_executed={}
    for current in [LAB/"scripts/check_motion_runtime.py",LAB/"src/vlm_memory_lab/control/segment_contract.py",
                    LAB/"src/vlm_memory_lab/control/motion_gate.py",
                    *sorted((LAB/"src/vlm_memory_lab/geometry").glob("*.py")),
                    LAB/"src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json"]:
        current_executed[str(current.relative_to(ROOT))]=sha(current)==sha(final_run/current.name)
    offline_attempts=[]
    for version in [1,2,3]:
        run=LAB/f"runs/m3_volume_sweep_20261114_v{version}";r=read(run/"volume_sweep.json")
        offline_attempts.append({"directory":str(run.relative_to(ROOT)),"passed":r["all_checks_passed"],
            "checks_passed":sum(r["checks"].values()),"checks_total":len(r["checks"]),
            "failed_checks":[k for k,v in r["checks"].items() if not v]})
    final_offline=read(LAB/"runs/m3_volume_sweep_20261114_v3/volume_sweep.json")
    gate=read(LAB/"runs/m2_motion_gate_contract_20261114_v1/motion_gate.json")
    preservation=read(summary/"preservation.json")
    # Rehash at delivery as well as comparing with the original planning receipt.
    protected_current={p:sha(ROOT/p)==v["expected"] for p,v in preservation["protected"].items()}
    offline_source_matches={}
    for current in [LAB/"scripts/check_free_volume_sweep.py",*sorted((LAB/"src/vlm_memory_lab/geometry").glob("*.py")),
                    LAB/"src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json"]:
        offline_source_matches[str(current.relative_to(ROOT))]=sha(current)==sha(LAB/"runs/m3_volume_sweep_20261114_v3"/current.name)
    checks={"final_offline_volume_and_sweep_passed":final_offline["all_checks_passed"],
        "final_offline_sources_match_current":all(offline_source_matches.values()),
        "motor_gate_contract_passed":gate["all_checks_passed"],
        "motor_gate_contract_source_matches":sha(LAB/"src/vlm_memory_lab/control/motion_gate.py")==sha(LAB/"runs/m2_motion_gate_contract_20261114_v1/motion_gate.py"),
        "both_native_attempts_passed":all(n["status"]=="passed" and n["checks_passed"]==n["checks_total"] for n in native),
        "final_native_sources_match_current":all(current_executed.values()),
        "native_sdk_error_logs_clear":all(not n["sdk_errors"] for n in native),
        "raw_motor_boundary_rechecked":all(raw_rechecks),
        "all_saved_captures_independent":all(n["captures"]==n["unique_capture_ids"] for n in native),
        "protected_files_unchanged":all(protected_current.values()),
        "frozen_sources_preserved":all(not v["mismatches"] for v in preservation["frozen"].values()),
        "previous_failure_preserved":not offline_attempts[0]["passed"]}
    snapshot=summary/"source";snapshot.mkdir(exist_ok=False)
    source_hashes={}
    sources=[LAB/"README.md",LAB/"PLAN.md",LAB/"PERCEPTION_MEMORY_VALIDATION.md",LAB/"VOLUME_SWEEP_VALIDATION.md",
        LAB/"scripts/check_motion_runtime.py",LAB/"scripts/check_free_volume_sweep.py",LAB/"scripts/check_motion_gate.py",
        LAB/"scripts/render_sweep_validation.py",Path(__file__).resolve(),
        LAB/"src/vlm_memory_lab/control/motion_gate.py",LAB/"src/vlm_memory_lab/control/segment_contract.py",
        LAB/"src/vlm_memory_lab/estimation/depth_motion.py",LAB/"src/vlm_memory_lab/estimation/v17_depth_core.py",
        LAB/"src/vlm_memory_lab/estimation/V17_DEPTH_PROVENANCE.json",LAB/"configs/nearfield_table_b_probe_v1.json",
        *sorted((LAB/"src/vlm_memory_lab/geometry").glob("*.py")),LAB/"src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json"]
    for source in sources:
        rel=source.relative_to(LAB);target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target);source_hashes[str(rel)]=sha(source)
    artifacts=[summary/"preservation.json",summary/"volume_sweep_validation.png"]
    for label,filename in [("m3_volume_sweep_20261114_v1","volume_sweep.json"),("m3_volume_sweep_20261114_v2","volume_sweep.json"),
        ("m3_volume_sweep_20261114_v3","volume_sweep.json"),("m2_motion_gate_contract_20261114_v1","motion_gate.json"),
        ("m2_gate_fault_native_20261114_v1","runtime.json"),("m2_gate_fault_native_20261114_v2","runtime.json")]:
        artifacts.append(LAB/"runs"/label/filename)
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"passed_scoped_components" if all(checks.values()) else "failed_audit",
        "previous_receipt":"vlm_memory_lab/runs/perception_memory_validation_receipt_20261114.json",
        "scope":"nominal volume evidence, signed body/brake sweeps and fixed-start injected-fault motor gate; no autonomous retreat",
        "milestones":{"M2":"interruption/refusal/native fault stops verified; general measured-space authorization pending",
            "M3":"occupied surfaces and nominal full-volume evidence available; complete body/rear coverage pending",
            "M4_to_M8":"not executed"},
        "source_snapshot":str(snapshot.relative_to(ROOT)),"source_sha256":source_hashes,
        "final_native_source_binding":current_executed,"final_offline_source_binding":offline_source_matches,
        "offline_attempts":offline_attempts,"motion_gate_contract":{"checks_passed":sum(gate["checks"].values()),"checks_total":len(gate["checks"])},
        "native_attempts":native,"measured_volume_candidates":final_offline["details"]["measured_classroom"]["candidate_volume_count"],
        "measured_volumes_supported":final_offline["details"]["measured_classroom"]["complete_2cm_volumes_supported"],
        "measured_body_reverse_authorized":False,"protected_files_match_original_audit":protected_current,
        "frozen_source_preservation":preservation["frozen"],
        "artifact_sha256":{str(p.relative_to(ROOT)):sha(p) for p in artifacts},
        "this_turn":{"native_motion_experiments":len(native),"distinct_nearfield_initial_conditions":1,
            "explicit_physics_steps":sum(n["explicit_steps"] for n in native),"navigation_runs":0,"VLM_calls":0,"SAM_calls":0,"training_runs":0},
        "gpu_after":subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader"],text=True).splitlines(),
        "checks":checks,"all_scoped_component_checks_passed":all(checks.values()),
        "limitations":["Both native attempts repeat one initial condition and use privileged fixed-start setup/containment for nonzero diagnostic motion.",
            "Synthetic full-volume and 20-degree corridor controls are not measured rear observations or physical retreat success.",
            "Source/query/depth budgets remain uncalibrated; nominal free-volume results never grant motor authority.",
            "Current front-only measurements cannot prove the complete body/rear; this turn validates refusal and stop behavior.",
            "Ground support, upright-body assumptions, dynamic rear safety, semantic VLM reliability and real-time performance remain separate.",
            "No original tasks/scoring/registers/frozen releases were changed, and no navigation or training was run."]}
    a.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"checks":checks,"this_turn":result["this_turn"]},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
