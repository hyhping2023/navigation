"""Bind offline acceleration, causal proposal probes and preserved failures."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
LAB=ROOT/"vlm_memory_lab"
RUNS=LAB/"runs"


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    if a.receipt.exists():raise RuntimeError("Do not overwrite a receipt")
    summary=RUNS/"control_readiness_validation_20261114"
    names={"selective":"m3_selective_volume_20261114_v1/selective_volume.json",
        "envelope":"m2_primitive_envelope_20261114_v2/primitive_envelope.json",
        "envelope_failed":"m2_primitive_envelope_20261114_v1/primitive_envelope.json",
        "pose":"m1_pose_consistency_20261114_v2/pose_consistency.json",
        "pose_previous":"m1_pose_consistency_20261114_v1/pose_consistency.json",
        "contract":"m3_selective_contract_20261114_v1/initial_cover_contract.json",
        "sweep":"m3_selective_sweep_regression_20261114_v1/volume_sweep.json",
        "vlm":"m4_vlm_context_20261114_v2/vlm_context.json",
        "vlm_audit":"m4_vlm_context_20261114_v2/input_audit.json",
        "vlm_failed_input":"m4_vlm_context_20261114_v1/input_audit.json",
        "vlm_previous":"m4_vlm_context_20261114_v1/vlm_context.json"}
    reports={key:read(RUNS/name) for key,name in names.items()}
    baseline=read(LAB/"environment_audit_20261114.json")["protected_before_sha256"]
    protected={name:{"expected":h,"actual":sha(ROOT/name),"unchanged":sha(ROOT/name)==h} for name,h in baseline.items()}
    frozen={}
    for label,base,manifest in [("depth_v17","depth_method/candidates/rgbd-v4-target-centered-v17/source","depth_method/candidates/rgbd-v4-target-centered-v17/source_sha256.json"),
        ("memory_v26","memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_snapshot","memory-bench/runs/recovery_scheduler_candidate_20261112_v3/source_sha256.json")]:
        entries=read(ROOT/manifest)
        bad=[name for name,h in entries.items() if not (ROOT/base/name).is_file() or sha(ROOT/base/name)!=h]
        frozen[label]={"manifest":manifest,"file_count":len(entries),"matched_count":len(entries)-len(bad),"mismatches":bad}
    previous=read(RUNS/"initial_evidence_validation_receipt_20261114.json")
    inherited={name:sha(LAB/name)==h for name,h in previous["source_sha256"].items()
        if name.startswith("src/") and name!="src/vlm_memory_lab/geometry/free_volume.py"}
    bindings={}
    pairs=[]
    def bind(directory,source_names):
        for source_name,snapshot_name in source_names:
            pairs.append((LAB/source_name,RUNS/directory/snapshot_name))
    geom="src/vlm_memory_lab/geometry/";est="src/vlm_memory_lab/estimation/"
    bind("m3_selective_volume_20261114_v1",[(geom+"free_volume.py","current_free_volume.py"),
        (geom+"selective_volume.py","selective_volume.py"),(geom+"initial_cover.py","initial_cover.py"),
        ("scripts/check_selective_volume.py","check_selective_volume.py")])
    pairs.append((RUNS/"initial_evidence_validation_20261114/source"/geom/"free_volume.py",RUNS/"m3_selective_volume_20261114_v1/frozen_baseline_free_volume.py"))
    bind("m2_primitive_envelope_20261114_v2",[(geom+n,n) for n in ["free_volume.py","swept_body.py","primitive_envelope.py","selective_volume.py"]]+[("scripts/check_primitive_envelope.py","check_primitive_envelope.py")])
    bind("m1_pose_consistency_20261114_v2",[(est+"pose_consistency.py","pose_consistency.py"),
        ("src/vlm_memory_lab/control/motion_gate.py","motion_gate.py"),("scripts/check_pose_consistency.py","check_pose_consistency.py"),
        ("configs/pose_consistency_probe_v1.json","pose_consistency_probe_v1.json")])
    bind("m3_selective_contract_20261114_v1",[(geom+"initial_cover.py","initial_cover.py"),("scripts/check_initial_cover_contract.py","check_initial_cover_contract.py")])
    bind("m3_selective_sweep_regression_20261114_v1",[(geom+n,n) for n in ["v17_pixel_volume.py","free_volume.py","swept_body.py","initial_cover.py","primitive_envelope.py","selective_volume.py"]]+[("scripts/check_free_volume_sweep.py","check_free_volume_sweep.py")])
    bind("m4_vlm_context_20261114_v2",[("scripts/check_vlm_context.py","check_vlm_context.py")])
    for current,snapshot in pairs:
        bindings[str(snapshot.relative_to(LAB))]={"current_or_baseline":str(current.relative_to(LAB)),"matched":sha(current)==sha(snapshot)}
    source_paths=[LAB/"README.md",LAB/"PLAN.md",LAB/"INITIAL_EVIDENCE_VALIDATION.md",LAB/"CONTROL_READINESS_VALIDATION.md",
        *sorted((LAB/"src").rglob("*.py")),LAB/"src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json",
        LAB/"src/vlm_memory_lab/estimation/V17_DEPTH_PROVENANCE.json",LAB/"configs/pose_consistency_probe_v1.json",
        LAB/"configs/initial_evidence_probe_v3.json",
        *[LAB/"scripts"/name for name in ["check_selective_volume.py","check_primitive_envelope.py","check_pose_consistency.py",
            "check_initial_cover_contract.py","check_free_volume_sweep.py","check_vlm_context.py","audit_vlm_context.py",
            "check_vlm.py","profile_initial_cover.py","render_control_readiness.py"]],Path(__file__).resolve()]
    syntax={str(path.relative_to(LAB)):True for path in source_paths if path.suffix==".py"}
    for name in syntax:ast.parse((LAB/name).read_text())
    link_checks={}
    # Repository documents only: external links and headings do not need local files.
    for doc in [p for p in source_paths if p.suffix==".md"]:
        missing=[]
        for target in re.findall(r"\]\(([^)]+)\)",doc.read_text()):
            if "://" in target or target.startswith("#"):continue
            path=(doc.parent/target.split("#",1)[0]).resolve()
            if path!=a.receipt.resolve() and not path.exists():missing.append(target)
        link_checks[str(doc.relative_to(LAB))]=missing
    env=reports["envelope"];pose=reports["pose"];vlm=reports["vlm"]
    timings=[r["envelope"]["wall_s"] for r in env["measured_motion_queries"]]
    checks={"selective_equivalence_checks_passed":reports["selective"]["all_checks_passed"],
        "complete_envelope_checks_passed":env["all_checks_passed"],"pose_consistency_and_padding_checks_passed":pose["all_checks_passed"],
        "original_contract_and_sweep_regressions_passed":all(reports[k]["all_checks_passed"] for k in ["contract","sweep"]),
        "vlm_final_output_contract_passed":all(vlm["checks"].values()),"vlm_final_input_chronology_passed":reports["vlm_audit"]["all_checks_passed"],
        "failed_envelope_and_failed_input_audit_preserved":not reports["envelope_failed"]["all_checks_passed"] and not reports["vlm_failed_input"]["all_checks_passed"],
        "both_pose_review_versions_preserved":reports["pose_previous"]["all_checks_passed"] and "query_cannot_shrink_allocated_padding_even_above_observed_floor" not in reports["pose_previous"]["checks"],
        "all_selected_run_source_snapshots_match":all(v["matched"] for v in bindings.values()),
        "unchanged_inherited_sources_except_documented_free_volume_hooks":all(inherited.values()),
        "protected_files_unchanged":all(v["unchanged"] for v in protected.values()),
        "frozen_sources_preserved":all(not v["mismatches"] for v in frozen.values()),
        "all_current_source_syntax_valid":all(syntax.values()),"document_links_exist":not any(link_checks.values()),
        "nominal_geometry_never_authorizes_motors":all(not r["envelope"]["result"]["motion_authorized"] for r in env["measured_motion_queries"]),
        "pose_bounds_and_future_growth_not_claimed_calibrated":not pose["motor_authority"] and all(not r["monitor"]["future_error_bound_validated"] for r in read(RUNS/"m1_pose_consistency_20261114_v2/causal_decisions.json")["clean"]),
        "vlm_actions_never_executed":vlm["actions_executed"]==reports["vlm_previous"]["actions_executed"]==0,
        "real_time_not_claimed":env["real_time_accepted"] is False and min(timings)>.2}
    (summary/"preservation.json").write_text(json.dumps({"protected":protected,"frozen":frozen,"source_bindings":bindings,"inherited_sources":inherited},indent=2)+"\n")
    snapshot=summary/"source";snapshot.mkdir(exist_ok=False)
    source_hashes={}
    for path in source_paths:
        rel=path.relative_to(LAB);out=snapshot/rel;out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,out);source_hashes[str(rel)]=sha(path)
    artifacts={summary/"preservation.json",summary/"control_readiness.png",RUNS/"initial_evidence_validation_receipt_20261114.json"}
    for name in names.values():
        directory=(RUNS/name).parent
        artifacts.update(p for p in directory.iterdir() if p.is_file())
        log=Path(str(directory)+".log")
        if log.exists():artifacts.add(log)
    for directory in [RUNS/"m3_cover_cprofile_20261114_v1"]:
        artifacts.update(p for p in directory.rglob("*") if p.is_file())
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"status":"passed_scoped_components" if all(checks.values()) else "failed_audit",
        "scope":"offline acceleration, observed cumulative disagreement, causal VLM proposals; no native closed-loop navigation",
        "previous_receipt":"vlm_memory_lab/runs/initial_evidence_validation_receipt_20261114.json",
        "source_snapshot":str(snapshot.relative_to(ROOT)),"source_sha256":source_hashes,"source_bindings":bindings,
        "protected_files":protected,"frozen_source_preservation":frozen,"inherited_source_preservation":inherited,
        "component_reports":{key:{"path":str((RUNS/name).relative_to(ROOT)),"sha256":sha(RUNS/name)} for key,name in names.items()},
        "component_counts":{key:{"passed":sum(reports[key]["checks"].values()),"total":len(reports[key]["checks"])} for key in ["selective","envelope","pose","contract","sweep"]},
        "timing_scope":"CPU offline geometry; envelope and sampled sweeps both use selective pixel proofs; one full query per direction",
        "scalar_median_s":{"reference":reports["selective"]["median_baseline_s"],"selective":reports["selective"]["median_fast_s"]},
        "full_motion_timing":env["measured_motion_queries"],"pose_fault_time_s":pose["first_fault"]["time_s"],
        "evaluation_only_first_yaw_violation_s":pose["evaluation_only"]["biased"]["first_yaw_budget_violation_s"],
        "vlm_final":{"input_groups":len(vlm["probes"]),"strict_raw_json_count":vlm["strict_raw_json_count"],
            "skills":[p["parsed"]["skill"] for p in vlm["probes"]],"latency_s":[p["seconds"] for p in vlm["probes"]],
            "uses_pose_monitor_snapshot_from_preserved_v1_replay":True,"model_calls_are_not_independent_task_trials":True},
        "this_turn":{"native_experiments":0,"explicit_physics_steps":0,"reused_native_capture":"m3_initial_evidence_capture_20261114_v1",
            "VLM_calls":vlm["attempted_calls"]+reports["vlm_previous"]["attempted_calls"],"chronology_accepted_VLM_calls":vlm["completed_calls"],
            "model_actions_executed":0,"navigation_runs":0,"SAM_calls":0,"training_runs":0},
        "artifact_sha256":{str(path.relative_to(ROOT)):sha(path) for path in sorted(artifacts)},
        "syntax_checks":syntax,"document_missing_links":link_checks,
        "gpu_after":subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader"],text=True).splitlines(),
        "checks":checks,"all_scoped_component_checks_passed":all(checks.values()),
        "limitations":["Static startup evidence is privileged and explicit; no-prior condition still fails.",
            "Measured equivalence and enclosure controls are finite checks, not a formal proof for every input.",
            "No calibrated pose-error upper bound or future-error growth guarantee; shared sensor errors can pass consistency.",
            "Full query costs exceed the 0.2 s segment; neither online timing nor motor stop latency is accepted.",
            "All final VLM proposals observe: no demonstrated progress, arrival, retreat, semantic accuracy or learned memory use.",
            "Raw model outputs require full JSON-fence normalization; direct raw JSON compliance is zero of four.",
            "No new native run, real-time, hardware, dynamic rear-safety or training acceptance."]}
    a.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"checks":checks,"component_counts":result["component_counts"],"this_turn":result["this_turn"]},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
