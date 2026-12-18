"""Measured classroom volume evidence plus labelled analytic sweep controls."""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.free_volume import FreeVolumeMemory, box_vertices, local_from_base
from vlm_memory_lab.geometry.swept_body import SweptBodyGuard, advance
from vlm_memory_lab.geometry.v17_pixel_volume import transform


def main():
    global FreeVolumeMemory
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--depth-replay-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--selective-volume",action="store_true")
    a=p.parse_args()
    if a.selective_volume:
        from vlm_memory_lab.geometry.selective_volume import SelectiveFreeVolumeMemory
        FreeVolumeMemory=SelectiveFreeVolumeMemory
    if a.output_dir.exists():raise RuntimeError("Use a new output directory")
    a.output_dir.mkdir(parents=True)
    checks,details={},{}
    def check(name,condition):checks[name]=bool(condition)
    def rejects(fn):
        try:fn();return False
        except ValueError:return True
    runtime=json.loads((a.runtime_dir/"runtime.json").read_text())
    replay=json.loads((a.depth_replay_dir/"clean_replay.json").read_text())
    if runtime["status"]!="passed" or not runtime["checks"]["every_capture_is_new"]:raise ValueError("unverified_runtime")
    provenance=json.loads((ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json").read_text())
    source=ROOT/provenance["source"]
    hashes={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
            for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)}
    extracted={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest()
            for n in ast.parse((ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/v17_pixel_volume.py").read_text()).body if isinstance(n,ast.FunctionDef)}
    check("frozen_volume_functions_unchanged",hashlib.sha256(source.read_bytes()).hexdigest()==provenance["source_sha256"] and
          all(hashes[n]==extracted[n] for n in provenance["functions"]) and
          all(hashlib.sha256(ast.get_source_segment(source.read_text(),n).encode()).hexdigest()==
              provenance["functions"][n.name]["source_text_sha256"]
              for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in provenance["functions"]))
    boxes=runtime["collision_bounds_from_current_usd"]
    guard=SweptBodyGuard(boxes)
    # Labelled analytic pinhole camera behind the robot, NOT a measured rear
    # camera, and NOT inserted into the classroom memory or used by a driver.
    k=np.array([[30.,0,40],[0,30.,40],[0,0,1.]])
    e=np.array([[0.,0,1.,-1.4],[-1.,0,0,0],[0,-1.,0,.6],[0,0,0,1.]])
    plane=np.full((80,80),2.5,np.float32)
    def synthetic(depth=plane,**kw):
        m=FreeVolumeMemory("synthetic",k,e,**kw)
        m.add(depth,[0,0,0],1.,1,anchor_id="synthetic",tracking_valid=True,
              position_budget_m=0.,yaw_budget_rad=0.)
        return m
    m=synthetic()
    small=box_vertices([-.1,-.1,.3],[.1,.1,.6])
    def proof(mem=m,now=1.,static=True,horizon=0.):
        return mem.prove(small,now,horizon_s=horizon,anchor_id="synthetic",static_scene=static,
            query_position_budget_m=0.,query_yaw_budget_rad=0.)
    check("analytic_complete_volume_positive_control",proof()["geometry_supported"])
    hole=plane.copy();hole[40,40]=np.nan
    check("one_invalid_intersecting_pixel_denies_volume",not proof(synthetic(hole))["geometry_supported"])
    near=plane.copy();near[40,40]=1.35
    check("thin_intersecting_surface_denies_volume",not proof(synthetic(near))["geometry_supported"])
    check("all_missing_depth_is_unknown",not proof(synthetic(np.full_like(plane,np.nan)))["geometry_supported"])
    check("near_range_no_return_is_unknown",not proof(synthetic(np.full_like(plane,.1)))["geometry_supported"])
    check("beyond_range_no_return_is_unknown",not proof(synthetic(np.full_like(plane,4.)))["geometry_supported"])
    check("historical_free_requires_static_assumption",proof(now=2.,static=True)["geometry_supported"] and not proof(now=2.,static=False)["geometry_supported"])
    check("whole_horizon_expires_before_motion",not proof(now=3.9,horizon=.2)["geometry_supported"])
    check("expired_free_returns_unknown",not proof(now=4.1)["geometry_supported"])
    check("future_query_rejected",not proof(now=.9)["geometry_supported"])
    check("wrong_anchor_query_rejected",not m.prove(small,1.,anchor_id="other")["geometry_supported"])
    old=m.last_time_s
    check("duplicate_frame_does_not_refresh",rejects(lambda:m.add(plane,[0,0,0],1.1,1,anchor_id="synthetic",tracking_valid=True)) and m.last_time_s==old)
    source_copy=plane.copy();immutable=synthetic(source_copy);source_copy[:]=np.nan
    check("archive_owns_immutable_depth",proof(immutable)["geometry_supported"] and not immutable.frames[0].depth.flags.writeable)
    invalid=synthetic()
    check("tracking_loss_invalidates_all_free",rejects(lambda:invalid.add(plane,[0,0,0],1.1,2,anchor_id="synthetic",tracking_valid=False)) and not proof(invalid)["geometry_supported"])
    check("old_epoch_cannot_thaw_by_reinsertion",rejects(lambda:invalid.add(plane,[0,0,0],1.2,3,anchor_id="synthetic",tracking_valid=True)))
    bounded=synthetic(maximum_frames=2)
    for i in range(2,5):bounded.add(plane,[0,0,0],float(i),i,anchor_id="synthetic",tracking_valid=True)
    check("archive_capacity_is_bounded",len(bounded.frames)==2 and bounded.frames[0].frame_id==3)
    def volume(vertices,horizon):
        return m.prove(vertices,1.,horizon_s=horizon,anchor_id="synthetic",static_scene=True,
            query_position_budget_m=0.,query_yaw_budget_rad=0.)
    motions={}
    for name,v,w in [("forward",.03,0),("reverse",-.03,0),("left",0,.1),("right",0,-.1)]:
        motions[name]=guard.assess([0,0,0],v,w,.2,volume,support_valid=True,tracking_valid=True)
        check("analytic_full_body_"+name,motions[name]["geometry_supported"])
    check("reverse_braking_uses_signed_velocity",math.isclose(motions["reverse"]["braking_distance_m"],.006) and
          motions["reverse"]["signed_speed_m_s"]<0)
    check("support_required",guard.assess([0,0,0],-.03,0,.2,volume,support_valid=False,tracking_valid=True)["reason"]=="ground_support_unproven")
    check("tracking_required",guard.assess([0,0,0],-.03,0,.2,volume,support_valid=True,tracking_valid=False)["reason"]=="tracking_invalid")
    # Obstacles deliberately miss the centre path and lower base band.
    side=guard.assess([0,0,0],-.03,0,.2,volume,support_valid=True,tracking_valid=True,occupied_points=[[0,.26,.7]])
    check("upper_side_obstacle_vetoes_clear_centerline",side["reason"]=="occupied_body_sweep" and "UpperCollider" in side["failed_body"])
    rear=guard.assess([0,0,0],-.03,0,.2,volume,support_valid=True,tracking_valid=True,occupied_points=[[-.381,0,.15]])
    check("prefix_braking_checked_beyond_command_endpoint",rear["reason"]=="occupied_body_sweep" and rear["sweep_kind"].startswith("brake"))
    # A narrow, explicitly synthetic corridor covers the old orientation.
    # Turning 20 degrees changes the swept body, despite the same centre path.
    def corridor(vertices,horizon):
        return {"geometry_supported":bool((abs(vertices[:,1]) <= .29).all()),"reason":"synthetic_corridor_boundary"}
    straight=guard.assess([0,0,0],-.03,0,.2,corridor,support_valid=True,tracking_valid=True)
    turned=guard.assess([0,0,math.radians(20)],-.03,0,.2,corridor,support_valid=True,tracking_valid=True)
    check("twenty_degree_alignment_changes_reverse_sweep",straight["geometry_supported"] and not turned["geometry_supported"])
    check("nonfinite_or_overspeed_rejected",rejects(lambda:guard.assess([0,0,0],-.031,0,.2,volume,support_valid=True,tracking_valid=True)) and
          rejects(lambda:guard.assess([0,0,math.nan],0,.1,.2,volume,support_valid=True,tracking_valid=True)))
    # Compare envelopes with dense independent integration, without a map or
    # depth oracle. Every physical box point at every interval is bounded.
    dense_ok=True
    for v,w in [(-.03,.1),(.03,-.1),(-.03,0),(0,.1)]:
        for t in np.linspace(0,.2,201):
            nearest=round(t/(.2/6))*(.2/6)
            exact=advance([0,0,.2],v,w,float(t));sample=advance([0,0,.2],v,w,nearest)
            # Corner displacements are bounded by the analytical point speed.
            for _,lo,hi in guard.boxes:
                vv=box_vertices(lo-[.04,.04,0],hi+[.04,.04,0])
                delta=transform(vv,local_from_base(exact))-transform(vv,local_from_base(sample))
                dense_ok &= bool((np.linalg.norm(delta[:,:2],axis=1) <= (abs(v)+guard.radius*abs(w))*(.2/6)/2+1e-10).all())
    check("continuous_command_envelope_dense_control",dense_ok)
    # Independently integrate linearly braking speed/gyro at 0.1 ms. Check the
    # physical padded body against the interval envelopes, including combined
    # translation/rotation with different signed directions.
    brake_dense_ok=True
    for v,w in [(-.03,.1),(.03,-.1),(-.03,0),(0,.1)]:
        trace=[]
        guard.assess([0,0,0],v,w,.2,lambda vv,hh:{"geometry_supported":True},
            support_valid=True,tracking_valid=True,audit_trace=trace)
        traces=[t for t in trace if t["prefix_s"]==0 and t["kind"].startswith("brake")]
        q=np.zeros(3); h=.0001; at=0
        total=guard.reaction+max(abs(v)/guard.deceleration,abs(w)/guard.angular_deceleration)
        for j in range(round(total/h)+1):
            stamp=j*h
            while at+1<len(traces) and traces[at+1]["brake_elapsed_s"] <= stamp+1e-10:at+=1
            enclosure=traces[at]
            for _,lo,hi in guard.boxes:
                actual=transform(box_vertices(lo-[.04,.04,0],hi+[.04,.04,0]),local_from_base(q))
                in_enclosure=transform(actual,np.linalg.inv(local_from_base(enclosure["pose"])))
                pad=np.array([.04+enclosure["extra_xy_m"],.04+enclosure["extra_xy_m"],0.])
                brake_dense_ok &= bool(((in_enclosure>=lo-pad-1e-8)&(in_enclosure<=hi+pad+1e-8)).all())
            mid=stamp+h/2
            vv=math.copysign(max(0,abs(v)-guard.deceleration*max(0,mid-guard.reaction)),v)
            ww=math.copysign(max(0,abs(w)-guard.angular_deceleration*max(0,mid-guard.reaction)),w)
            q[:2]+=h*vv*np.array([math.cos(q[2]+ww*h/2),math.sin(q[2]+ww*h/2)])
            q[2]+=h*ww
    check("continuous_brake_envelope_independent_0p1ms_integration",brake_dense_ok)
    # Source and query yaw budgets act around their respective base origins,
    # rather than incorrectly around the elevated camera optical centre.
    budgeted=synthetic()
    budget_proof=budgeted.prove(small,1.,anchor_id="synthetic",static_scene=True,
        query_position_budget_m=.01,query_yaw_budget_rad=.02,query_origin_xy=[.5,0])
    expected=.01+.02*np.max(np.linalg.norm(small[:,:2]-[.5,0],axis=1))
    check("yaw_budget_uses_explicit_query_base_origin",budget_proof["geometry_supported"] and
        math.isclose(budget_proof["uncertainty_padding_xy_m"],expected,abs_tol=1e-12))
    check("nominal_geometry_never_grants_motor_authority",all(not x["motion_authorized"] for x in motions.values()) and not proof()["motion_authorized"])
    details["analytic_controls"]={"source":"synthetic uniform depth plane and corridor, not classroom captures",
        "motions":motions,"upper_side_obstacle":side,"braking_obstacle":rear,"corridor_straight":straight,"corridor_turned":turned}

    observations={c["step"]:c for c in runtime["captures"]}
    poses=np.asarray(replay["wheel_imu_poses"])
    optical=optical_to_base(runtime["camera_opengl_to_base_row_matrices"]["depth"])
    first=np.load(a.runtime_dir/f"rgbd_{replay['states'][0]['step']:05d}.npz")
    real=FreeVolumeMemory("capture_120",first["depth_K"],optical)
    measured_inputs=[]
    for state,pose in zip(replay["states"],poses):
        c=observations[state["step"]]
        frame=np.load(a.runtime_dir/f"rgbd_{state['step']:05d}.npz")
        real.add(frame["depth_optical_z_m"],pose,state["time_s"],c["depth_frame"][0],
            anchor_id="capture_120",tracking_valid=state["valid"])
        measured_inputs.append({"depth_file":str(a.runtime_dir/f"rgbd_{state['step']:05d}.npz"),
            "time_s":state["time_s"],"frame_id":c["depth_frame"][0],"local_pose":pose.tolist(),"tracking_valid":state["valid"]})
    now=replay["states"][-1]["time_s"]
    patches=[]
    for x in [.4,.6,.8]:
        for y in [-.3,0,.3]:
            for z in [.1,.3,.5,.7]:
                center=np.array([x,y,z])
                result=real.prove(box_vertices(center-.01,center+.01),now,anchor_id=real.anchor_id,static_scene=False)
                patches.append({"center_m":center.tolist(),**result})
    check("real_depth_proves_some_complete_nearfield_volumes",sum(p["geometry_supported"] for p in patches)>0)
    real_motions={}
    for name,v,w in [("forward",.03,0),("reverse",-.03,0),("turn_after_alignment",0,.1)]:
        # Support true isolates the volume question; it is not a sensor-derived
        # ground certificate, nor an authorization to use the simulator floor.
        real_motions[name]=guard.assess(poses[-1],v,w,.2,
            lambda vertices,horizon:real.prove(vertices,now,horizon_s=horizon,
                anchor_id=real.anchor_id,static_scene=True,query_origin_xy=poses[-1][:2]),support_valid=True,tracking_valid=True)
    check("front_only_depth_does_not_invent_rear_body_clearance",not real_motions["reverse"]["geometry_supported"] and
          real_motions["reverse"]["reason"]=="volume_not_proven_by_valid_depth")
    check("actual_front_motion_also_requires_complete_body_evidence",not real_motions["forward"]["geometry_supported"])
    check("source_times_are_not_refreshed_by_query",all(real.prove(box_vertices([.5,-.01,.2],[.52,.01,.22]),now+4,
        anchor_id=real.anchor_id,static_scene=True)["reason"]=="no_evidence_covering_braking_horizon" for _ in range(2)))
    check("classroom_inputs_exclude_world_pose_and_commands",all(not any(t in k for t in ["world","eval_only","request","command"]) for row in measured_inputs for k in row))
    details["measured_classroom"]={"archive_frames":len(real.frames),"input_frames":len(measured_inputs),
        "complete_2cm_volumes_supported":sum(p["geometry_supported"] for p in patches),"candidate_volume_count":len(patches),
        "volume_patches":patches,"motion_queries":real_motions,"support_true_only_to_isolate_volume_question":True}
    (a.output_dir/"sensor_inputs.json").write_text(json.dumps(measured_inputs,indent=2)+"\n")
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline nominal volume and signed full-body sweep checks; no new physical motion",
        "runtime_dir":str(a.runtime_dir),"depth_replay_dir":str(a.depth_replay_dir),"checks":checks,
        "all_checks_passed":all(checks.values()),"details":details,
        "limitations":["Uniform synthetic rear camera is a labelled positive control only, never a real sensor or driver input.",
            "Actual front-only classroom observations do not prove the complete body or rear swept space.",
            "Historic free space requires an explicit static-scene assumption and expiry through the complete stop horizon.",
            "Depth/pose budgets remain uncalibrated; geometry results never authorize motors.",
            "Ground-contact band below 20 mm is excluded; support requires a separate valid certificate.",
            "No VLM, semantic arrival, completed approach/retreat, dynamic safety or real-time acceptance."]}
    (a.output_dir/"volume_sweep.json").write_text(json.dumps(result,indent=2)+"\n")
    for source in [Path(__file__),*sorted((ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry").glob("*.py")),
                   ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/V17_VOLUME_PROVENANCE.json"]:
        shutil.copy2(source,a.output_dir/source.name)
    print(json.dumps({"checks":checks,"supported_real_volumes":details["measured_classroom"]["complete_2cm_volumes_supported"],
                      "real_motion_queries":real_motions},indent=2))
    return 0 if all(checks.values()) else 2


if __name__=="__main__":raise SystemExit(main())
