"""Causal cumulative-disagreement checks; simulator poses score only afterwards."""
import argparse
from dataclasses import replace
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.control.motion_gate import LatchedMotionGate,MotionLease
from vlm_memory_lab.estimation.depth_motion import matrix,optical_to_base,vector,wrap
from vlm_memory_lab.estimation.pose_consistency import PoseConsistencyMonitor,PoseBudgetGatedCover
from vlm_memory_lab.geometry.free_volume import box_vertices,local_from_base
from vlm_memory_lab.geometry.initial_cover import FixedInitialClearance,InitialDepthCover
from vlm_memory_lab.geometry.selective_volume import SelectiveFreeVolumeMemory
from vlm_memory_lab.geometry.swept_body import SweptBodyGuard
from vlm_memory_lab.geometry.v17_pixel_volume import transform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--replay-dir",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True);p.add_argument("--initial-config",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(a.config.read_text());initial_cfg=json.loads(a.initial_config.read_text())
    clean=json.loads((a.replay_dir/"clean_replay.json").read_text());perturbed=json.loads((a.replay_dir/"perturbed_replay.json").read_text())
    rt=json.loads((a.runtime_dir/"runtime.json").read_text());anchor="pose_budget_probe"
    first=np.load(a.runtime_dir/f"rgbd_{clean['states'][0]['step']:05d}.npz")
    e=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["depth"])
    def memory():return SelectiveFreeVolumeMemory(anchor,first["depth_K"],e)
    def monitor(on_fault=None):return PoseConsistencyMonitor(anchor,**{k:cfg[k] for k in ["allocated_position_m","allocated_yaw_rad","position_reserve_m","yaw_reserve_rad","maximum_observation_gap_s"]},on_fault=on_fault)
    def run(replay,label):
        mem=memory();m=monitor(mem.invalidate);gate=LatchedMotionGate(allow_fixed_setup_diagnostic=True)
        lease=MotionLease(label,anchor,1.,16.,True,False,.03,0.,.3,kind="privileged_fixed_setup_diagnostic")
        rows=[]
        for i,(s,sp) in enumerate(zip(replay["states"],replay["wheel_imu_poses"])):
            state=m.update(sp,s["visual_local_pose"],s["time_s"],i+10,anchor_id=anchor,
                depth_geometry_qualified=s["valid"],anchor_only=i==0)
            # A labelled offline command-boundary integration. No wheel write
            # or simulation occurs here; initial anchor-only observation waits.
            event=None;v=0.
            if i>0:v,_,event=gate.filter(label,.03,0.,s["time_s"],anchor_id=anchor,tracking_valid=state["consistent"],lease=lease)
            rows.append({"step":s["step"],"time_s":s["time_s"],"sensor_pose":sp,"qualified_depth_pose":s["visual_local_pose"],
                "monitor":state,"offline_command_if_executed_m_s":v,"motor_gate":event})
        return rows,mem,m
    clean_rows,clean_mem,clean_monitor=run(clean,"clean_offline_request")
    fault_rows,fault_mem,fault_monitor=run(perturbed,"biased_offline_request")
    checks={}
    checks["clean_qualified_stream_stays_consistent"]=all(r["monitor"]["consistent"] for r in clean_rows[1:])
    first_fault=next((r for r in fault_rows if r["monitor"]["latched_fault"]),None)
    checks["small_interval_bias_accumulates_to_rejection"]=first_fault is not None and first_fault["monitor"]["reason"]=="cumulative_yaw_disagreement"
    checks["fault_invalidates_geometry_archive_immediately"]=not fault_mem.tracking_valid
    checks["fault_zeroes_offline_command_and_never_resumes"]=first_fault is not None and all(r["offline_command_if_executed_m_s"]==0 for r in fault_rows if r["time_s"]>=first_fault["time_s"])
    checks["initial_anchor_waits_for_qualified_geometry"]=not clean_rows[0]["monitor"]["consistent"] and clean_rows[0]["offline_command_if_executed_m_s"]==0
    checks["no_snapshot_claims_calibrated_or_future_bounds"]=all(not r["monitor"]["bound_calibrated"] and not r["monitor"]["future_error_bound_validated"] and not r["monitor"]["motion_authorized"] for r in [*clean_rows,*fault_rows])
    # Additional labelled pose-only faults; no registration or physical samples
    # are invented. They test the monitor, not a new estimator benchmark.
    position_rows=[];negative_rows=[]
    for label,factor,bias,output in [("position_x2",2.,0.,position_rows),("negative_yaw_bias",1.,-.015,negative_rows)]:
        m=monitor()
        for i,(s,sp) in enumerate(zip(clean["states"],clean["wheel_imu_poses"])):
            x,y,yaw=sp;sensor=[x*factor,y*factor,yaw+bias*(s["time_s"]-1.)]
            output.append(m.update(sensor,s["visual_local_pose"],s["time_s"],i+10,anchor_id=anchor,depth_geometry_qualified=s["valid"],anchor_only=i==0))
    checks["translation_only_cumulative_disagreement_rejected"]=any(s["reason"]=="cumulative_position_disagreement" for s in position_rows)
    checks["negative_yaw_bias_rejected"]=any(s["reason"]=="cumulative_yaw_disagreement" for s in negative_rows)
    def begin():
        m=monitor();m.update([0,0,0],[0,0,0],1.,10,anchor_id=anchor,depth_geometry_qualified=False,anchor_only=True)
        m.update([0,0,0],[0,0,0],1.1,11,anchor_id=anchor,depth_geometry_qualified=True);return m
    m=begin();state=m.update([0,0,0],[0,0,0],1.2,12,anchor_id="other_epoch",depth_geometry_qualified=True)
    checks["changed_anchor_latches_stop"]=state["latched_fault"] and state["reason"]=="pose_anchor_changed"
    m=begin();state=m.snapshot(1.3)
    checks["stale_depth_observation_latches_stop"]=state["latched_fault"] and state["reason"]=="pose_observation_gap"
    state=m.update([0,0,0],[0,0,0],1.4,14,anchor_id=anchor,depth_geometry_qualified=True)
    checks["fresh_geometry_cannot_clear_latched_fault"]=not state["consistent"]
    m=begin();state=m.update([0,0,0],[0,0,0],1.2,12,anchor_id=anchor,depth_geometry_qualified=False)
    checks["unqualified_depth_cannot_be_replaced_by_odometry"]=state["reason"]=="depth_geometry_unqualified"
    m=begin();old=m.last_time_s
    try:m.update([0,0,0],[0,0,0],1.2,11,anchor_id=anchor,depth_geometry_qualified=True);duplicate=False
    except ValueError:duplicate=True
    checks["duplicate_does_not_refresh_observation_time"]=duplicate and m.last_time_s==old and m.latched_reason is not None
    m=begin();state=m.update([0,0,math.pi-.001],[0,0,-math.pi+.001],1.2,12,anchor_id=anchor,depth_geometry_qualified=True)
    checks["heading_wrap_is_not_a_false_large_disagreement"]=state["consistent"]
    m=begin();x=m.update([0,0,.006],[0,0,0],1.2,12,anchor_id=anchor,depth_geometry_qualified=True)
    y=m.update([0,0,0],[0,0,0],1.3,13,anchor_id=anchor,depth_geometry_qualified=True)
    checks["observed_budget_floor_never_shrinks_automatically"]=x["yaw_disagreement_lower_bound_rad"]==y["yaw_disagreement_lower_bound_rad"]
    # Couple the monitor to the actual peak-volume query without lowering any
    # of its original pose/depth/physical margins.
    peak=int(np.argmax(np.asarray(clean["wheel_imu_poses"])[:,0]));pose=np.asarray(clean["wheel_imu_poses"][peak]);now=clean["states"][peak]["time_s"]
    mem=memory();m=monitor(mem.invalidate);observations={c["step"]:c for c in rt["captures"]}
    for i,(s,sp) in enumerate(zip(clean["states"][:peak+1],clean["wheel_imu_poses"])):
        f=np.load(a.runtime_dir/f"rgbd_{s['step']:05d}.npz")
        mem.add(f["depth_optical_z_m"],sp,s["time_s"],observations[s["step"]]["depth_frame"][0],anchor_id=anchor,tracking_valid=s["valid"])
        m.update(sp,s["visual_local_pose"],s["time_s"],i+10,anchor_id=anchor,depth_geometry_qualified=s["valid"],anchor_only=i==0)
    prior=FixedInitialClearance(anchor,"explicit_peak_setup_condition",1.,16.,(0,0),.5,(.02,1.15),.005,initial_cfg["cropped_front_x_m"],initial_cfg["front_crop_exempt_below_z_m"])
    base=InitialDepthCover(mem,prior);gated=PoseBudgetGatedCover(base,m)
    body=SweptBodyGuard(rt["collision_bounds_from_current_usd"]);_,lo,hi=body.boxes[0]
    vertices=transform(box_vertices(lo-[.04,.04,0],hi+[.04,.04,0]),local_from_base(pose))
    kwargs={"horizon_s":.5,"anchor_id":anchor,"static_scene":True,"query_origin_xy":pose[:2],"query_position_budget_m":.01,"query_yaw_budget_rad":.01}
    original=base.prove(vertices,now,**kwargs);checked=gated.prove(vertices,now,**kwargs)
    checks["clean_budget_gate_preserves_original_geometry_and_margins"]={k:v for k,v in checked.items() if k!="pose_consistency"}==original and checked["geometry_supported"]
    tight=gated.prove(vertices,now,**dict(kwargs,query_position_budget_m=.001))
    checks["query_cannot_shrink_below_observed_budget_floor"]=tight["reason"]=="query_pose_budget_below_observed_disagreement"
    intermediate=gated.prove(vertices,now,**dict(kwargs,query_position_budget_m=.009,query_yaw_budget_rad=.009))
    checks["query_cannot_shrink_allocated_padding_even_above_observed_floor"]=intermediate["reason"]=="query_pose_budget_below_allocation"
    fault_gate=PoseBudgetGatedCover(base,fault_monitor)
    stopped=fault_gate.prove(vertices,fault_rows[-1]["time_s"],**kwargs)
    checks["biased_budget_blocks_geometry_despite_startup_prior"]=not stopped["geometry_supported"] and not mem.tracking_valid
    lease=MotionLease("general",anchor,now,now+1,True,False,.03,0.,.3)
    _,_,event=LatchedMotionGate().filter("general",.03,0.,now,anchor_id=anchor,tracking_valid=True,lease=lease)
    checks["consistent_geometry_still_cannot_validate_motor_lease"]=event["reason"]=="uncalibrated_evidence_budgets"
    # Commit causal decisions BEFORE world pose is opened for scoring.
    (a.output_dir/"causal_decisions.json").write_text(json.dumps({"clean":clean_rows,"biased":fault_rows,
        "position_only_fault":position_rows,"negative_yaw_fault":negative_rows},indent=2)+"\n")
    raw=json.loads((a.runtime_dir/"motion_samples.json").read_text());rows={s["step"]:s for s in raw}
    def yaw(q):
        x,y,z,w=q;return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    origin_row=rows[clean["states"][0]["step"]]
    origin=matrix([*origin_row["root_pos_w_eval_only"][:2],yaw(origin_row["root_quat_xyzw_eval_only"])])
    evaluation={}
    for label,trajectory in [("clean",clean_rows),("biased",fault_rows)]:
        errors=[]
        for d in trajectory:
            s=rows[d["step"]];gt=vector(np.linalg.inv(origin)@matrix([*s["root_pos_w_eval_only"][:2],yaw(s["root_quat_xyzw_eval_only"])]))
            sensor=np.array(d["sensor_pose"])
            errors.append({"time_s":d["time_s"],"position_m":float(np.linalg.norm(sensor[:2]-gt[:2])),"yaw_rad":abs(wrap(sensor[2]-gt[2]))})
        evaluation[label]={"position_peak_m":max(x["position_m"] for x in errors),"yaw_peak_rad":max(x["yaw_rad"] for x in errors),
            "first_yaw_budget_violation_s":next((x["time_s"] for x in errors if x["yaw_rad"]>.01),None),"errors":errors}
    violation=evaluation["biased"]["first_yaw_budget_violation_s"]
    checks["fixture_bias_stop_precedes_first_actual_yaw_allocation_violation"]=first_fault is not None and violation is not None and first_fault["time_s"]<violation
    checks["clean_actual_errors_fit_declared_fixture_allocation"]=evaluation["clean"]["position_peak_m"]<.01 and evaluation["clean"]["yaw_peak_rad"]<.01
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline cumulative-consistency monitor and nominal geometry gate; physical actions executed=0",
        "config":cfg,"checks":checks,"all_checks_passed":all(checks.values()),"first_fault":first_fault,
        "evaluation_only":evaluation,"clean_geometry_example":checked,"biased_geometry_example":stopped,
        "decisions_committed_before_world_pose_evaluation":True,"physical_actions_executed":0,"motor_authority":False,
        "limitations":["Consistency floors are not calibrated upper confidence bounds; common-mode sensor errors can remain undetected.",
            "Depth geometry shares odometry initialization; the discrepancy signal is not an independent ground-truth sensor.",
            "Fault-stop timing is an offline 10 Hz command-boundary replay, not native motor latency or a hardware guarantee.",
            "Future error growth, long paths, true slip/noise and dynamic safety remain unvalidated; no general motor permission is granted."]}
    (a.output_dir/"pose_consistency.json").write_text(json.dumps(result,indent=2)+"\n")
    for source in [Path(__file__),a.config,ROOT/"vlm_memory_lab/src/vlm_memory_lab/estimation/pose_consistency.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/control/motion_gate.py"]:shutil.copy2(source,a.output_dir/source.name)
    print(json.dumps({"checks":checks,"first_fault_time_s":first_fault["time_s"] if first_fault else None,
        "first_gt_yaw_budget_violation_s":violation},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
