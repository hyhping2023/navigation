"""Independently inspect actual source chronology, wheel writes and target error."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np


def yaw(q):
    x,y,z,w=q
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--queue-dir",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    a=p.parse_args();out=a.runtime_dir/"independent_audit.json"
    if out.exists():raise RuntimeError("Do not overwrite an audit")
    rt=json.loads((a.runtime_dir/"runtime.json").read_text());cfg=json.loads(a.protocol.read_text())
    samples=json.loads((a.runtime_dir/"motion_samples.json").read_text());by_step={r["step"]:r for r in samples}
    turns=rt["decision_probe"]["turns"];checks={};details=[]
    ground=rt["current_view_grounding"]
    checks["current_grounding_physics_paused"]=ground["pause_steps"]==0
    checks["all_model_waits_stopped_and_frozen"]=all(t["pause"]["step_before"]==t["pause"]["step_after"] and t["pause"]["sim_time_advanced_s"]==0 and all(v==0 for v in t["pause"]["wheel_targets_before"]) for t in turns)
    for t in turns:
        context=t["context"];now=context["simulation_time_s"];commit=t["commit"]
        req=a.queue_dir/f"request_{t['response']['request_id']}.json"
        checks[f"request_binding_obs_{context['observation_id']}"]=hashlib.sha256(req.read_bytes()).hexdigest()==t["response"]["request_sha256"]
        checks[f"input_causal_obs_{context['observation_id']}"]=context["pose_consistency"]["last_observed_s"]<=now and context["target_relative_measurement"]["observed_s"]<=now
        frame=next(c for c in rt["captures"] if c["depth_frame"]==[commit["commit_frame_id"]])
        row=by_step[frame["step"]]
        checks[f"new_stopped_revalidation_obs_{context['observation_id']}"]=frame["time_s"]>now and frame["time_s"]-now<=cfg["maximum_revalidation_gap_s"]+1e-8 and max(abs(v) for v in row["joint_vel_rad_s"])<.02 and max(abs(v) for v in row["wheel_targets_rad_s"])==0
        # The target plane and pose are read only now, after all model decisions
        # and wheel commands have been written. They never enter the controller.
        setup=json.loads((a.runtime_dir/"setup_pose_eval_only.json").read_text())
        target_x=setup["reference_asset_front_x_m"]
        angle=yaw(row["root_quat_xyzw_eval_only"])
        normal=np.array([math.cos(angle),-math.sin(angle)])
        support=max(float(np.max(np.array([[x,y] for x in [b["bounds_base_m"][0][0],b["bounds_base_m"][1][0]] for y in [b["bounds_base_m"][0][1],b["bounds_base_m"][1][1]]])@normal)) for b in rt["collision_bounds_from_current_usd"])
        expected_gap=target_x-row["root_pos_w_eval_only"][0]-support
        metric=commit["target"];error=abs(metric["front_clearance_estimate_m"]-expected_gap) if metric["valid"] else None
        yaw_error=abs(math.atan2(math.sin(metric["face_normal_yaw_rad"]+angle),math.cos(metric["face_normal_yaw_rad"]+angle))) if metric["valid"] else None
        details.append({"observation_id":context["observation_id"],"commit_frame_id":commit["commit_frame_id"],
            "measured_gap_m":metric.get("front_clearance_estimate_m"),"expected_gap_eval_only_m":expected_gap,
            "absolute_gap_error_eval_only_m":error,"normal_yaw_error_eval_only_rad":yaw_error})
    motion_rows=[r for r in samples if max(abs(x) for x in r["wheel_targets_rad_s"])>0]
    checks["at_least_one_model_selected_segment_executed"]=len(rt["segments"])>0
    checks["every_nonzero_write_has_diagnostic_lease"]=bool(motion_rows) and all(r["motion_gate"] and r["motion_gate"]["allowed"] and r["motion_gate"]["reason"]=="privileged_fixed_setup_diagnostic" for r in motion_rows)
    checks["every_segment_bound_to_admitted_VLM_proposal"]=all(any(t.get("feedback",{}).get("request_id")==s["request"]["request_id"] and t["commit"]["admitted"] and t["parsed"]["skill"]==s["skill"] for t in turns) for s in rt["segments"])
    checks["segment_progress_never_marks_arrival"]=all(s["feedback"]["goal_status"]=="unchanged" and s["feedback"]["needs_new_vlm_decision"] for s in rt["segments"])
    checks["finished_request_replay_does_not_resume"]=all(not t.get("request_replay_reaccepted",False) for t in turns)
    rejected=[t for t in turns if not t["commit"]["admitted"]]
    last_reject_step=next((c["step"] for c in rt["captures"] if rejected and c["depth_frame"]==[rejected[0]["commit"]["commit_frame_id"]]),None)
    checks["rejection_has_no_subsequent_nonzero_targets"]=last_reject_step is None or all(max(abs(v) for v in r["wheel_targets_rad_s"])==0 for r in samples if r["step"]>=last_reject_step)
    checks["all_target_gaps_match_declared_development_tolerance"]=all(d["absolute_gap_error_eval_only_m"] is not None and d["absolute_gap_error_eval_only_m"]<=cfg["maximum_target_front_metric_error_m"] for d in details)
    checks["target_normals_match_declared_development_tolerance"]=all(d["normal_yaw_error_eval_only_rad"] is not None and d["normal_yaw_error_eval_only_rad"]<=cfg["maximum_target_normal_yaw_error_rad"] for d in details)
    checks["braking_within_original_limit"]=all(s["braking_translation_eval_only_m"]<=cfg["maximum_stop_translation_m"] for s in rt["segments"])
    checks["fixed_setup_containment_kept"]=rt["maximum_center_displacement_eval_only_m"]<cfg["maximum_center_displacement_m"]
    checks["no_general_depth_motor_permission"]=all(not t["commit"]["general_motor_permission"] and not t["commit"]["geometry"]["motion_authorized"] for t in turns)
    checks["no_environment_contacts"]=not any(c["environment_collision"] for c in json.loads((a.runtime_dir/"contacts.json").read_text()))
    log=Path(str(a.runtime_dir)+".log").read_text()
    # Protobuf startup emits an E0000 duplicate descriptor line separately;
    # preserve it as a runtime diagnostic rather than claiming an error-free SDK.
    sdk_errors=[l for l in log.splitlines() if "[Error]" in l or "[Fatal]" in l]
    startup_diagnostics=[l for l in log.splitlines() if l.startswith("E0000")]
    checks["no_Kit_error_or_fatal_lines"]=not sdk_errors
    result={"scope":"post-run causal actuation and target-grounding development audit, not navigation success",
        "checks":checks,"all_checks_passed":all(checks.values()),"target_evaluation_only":details,
        "physical_steps":rt["completed_steps"],"actual_segments":len(rt["segments"]),"nonzero_wheel_writes":len(motion_rows),
        "Kit_error_lines":sdk_errors,"protobuf_startup_diagnostics_preserved":startup_diagnostics,
        "navigation_success_claimed":False,"general_motor_authority":False}
    out.write_text(json.dumps(result,indent=2)+"\n")
    shutil.copy2(__file__,a.runtime_dir/Path(__file__).name);shutil.copy2(a.protocol,a.runtime_dir/a.protocol.name)
    print(json.dumps(result,indent=2));return 0 if result["all_checks_passed"] else 2


if __name__=="__main__":raise SystemExit(main())
