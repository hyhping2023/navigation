"""Verify fresh native depth/gyro/encoder intervals; GT is used only after replay."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vlm_memory_lab/src"))
from vlm_memory_lab.estimation.depth_motion import cloud, matrix, optical_to_base, quality, vector, verify_depth_motion
from vlm_memory_lab.estimation.v17_depth_core import fit_depth_se2_clouds
from vlm_memory_lab.estimation.wheel_imu import MotionMeasurement, WheelImuOdometry


def validate_captures(captures):
    last_time = -math.inf
    last_rgb = last_depth = -1
    for c in captures:
        if c["time_s"] <= last_time or c["rgb_frame"][0] <= last_rgb or c["depth_frame"][0] <= last_depth:
            raise ValueError("duplicate_or_noncausal_capture")
        for key in ["rgb_sensor_timestamp_s", "depth_sensor_timestamp_s"]:
            if key not in c or abs(c[key][0]-c["time_s"]) > 2e-5:
                raise ValueError("unverified_capture_timestamp")
        last_time, last_rgb, last_depth = c["time_s"], c["rgb_frame"][0], c["depth_frame"][0]


def replay(folder, report, measurements, captures, encoder_scale=1., gyro_bias_error=0.):
    calibration = report["wheel_geometry_from_usd"]
    bias = report["stationary_calibration"]["gyro_bias_body_rad_s"][2]
    estimator = WheelImuOdometry(np.mean(calibration["radii_m"]), bias, 2/120)
    sensor_pose = {}
    for sample in measurements:
        m = MotionMeasurement(sample.time_s, sample.left_position_rad*encoder_scale,
            sample.right_position_rad*encoder_scale, sample.gyro_z_rad_s+gyro_bias_error)
        sensor_pose[round(m.time_s*120)] = estimator.update(m)
    e = optical_to_base(report["camera_opengl_to_base_row_matrices"]["depth"])
    states, intervals = [], []
    fused = np.zeros(3)
    visual = np.zeros(3)
    anchor_fused = fused.copy()
    anchor_visual = visual.copy()
    reference = captures[0]
    def load(c):
        return np.load(folder / f"rgbd_{c['step']:05d}.npz")
    old = load(reference)
    first_sensor = sensor_pose[reference["step"]]
    states.append({"step":reference["step"],"time_s":reference["time_s"],"valid":True,
                   "fused_local_pose":fused.tolist(),"visual_local_pose":visual.tolist(),"reason":"local_origin_only"})
    for current in captures[1:]:
        frame = load(current)
        a, b = sensor_pose[reference["step"]], sensor_pose[current["step"]]
        prior = vector(np.linalg.inv(matrix([a.x_m,a.y_m,a.yaw_rad])) @ matrix([b.x_m,b.y_m,b.yaw_rad]))
        delta, diagnostic = verify_depth_motion(old["depth_optical_z_m"],frame["depth_optical_z_m"],
            frame["depth_K"],e,prior,current["time_s"]-reference["time_s"])
        diagnostic.update(reference_step=reference["step"],current_step=current["step"],
                          reference_time_s=reference["time_s"],current_time_s=current["time_s"])
        intervals.append(diagnostic)
        if delta is not None:
            fused = vector(matrix(anchor_fused) @ matrix(delta))
            visual = vector(matrix(anchor_visual) @ matrix(diagnostic["visual_delta"]))
            if current["time_s"]-reference["time_s"] >= .4-1e-7:
                reference, old = current, frame
                anchor_fused, anchor_visual = fused.copy(), visual.copy()
        states.append({"step":current["step"],"time_s":current["time_s"],"valid":delta is not None,
                       "fused_local_pose":fused.tolist(),"visual_local_pose":visual.tolist(),"reason":diagnostic["reason"]})
    sensor_states = []
    origin = matrix([first_sensor.x_m,first_sensor.y_m,first_sensor.yaw_rad])
    for c in captures:
        p = sensor_pose[c["step"]]
        sensor_states.append(vector(np.linalg.inv(origin) @ matrix([p.x_m,p.y_m,p.yaw_rad])).tolist())
    return states, intervals, sensor_states


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True)
    p.add_argument("--legacy-runtime-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise RuntimeError("Use a new output directory")
    a.output_dir.mkdir(parents=True)
    report=json.loads((a.runtime_dir/"runtime.json").read_text())
    validate_captures(report["captures"])
    if report["status"]!="passed":raise ValueError("runtime_not_passed")
    protocol={"source":"v17 pure core; original rank/inlier/residual/cycle/innovation gates retained",
        "densities":[6,4],"position_error_limit_m":.01,"yaw_error_limit_rad":math.radians(1.),
        "pose_update":"measured registration to fixed keyframe, promoted every 0.4 s after acceptance",
        "minimum_accepted_interval_ratio":.95,"perturbation":{"encoder_scale":1.25,"gyro_bias_error_rad_s":.015},
        "world_pose_used_for_estimation":False,"command_used_for_estimation":False}
    (a.output_dir/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    raw=json.loads((a.runtime_dir/"motion_samples.json").read_text())
    start=report["segments"][0]["start_step"]
    captures=[c for c in report["captures"] if c["step"]>=start]
    measurements=[MotionMeasurement(r["time_s"],*r["joint_pos_rad"],r["imu_gyro_body_rad_s"][2]) for r in raw]
    inputs={"camera_opengl_to_base_row_matrices":report["camera_opengl_to_base_row_matrices"],
            "wheel_geometry_from_usd":report["wheel_geometry_from_usd"],
            "stationary_calibration":report["stationary_calibration"],"captures":captures,
            "motion_measurements":[asdict(m) for m in measurements]}
    (a.output_dir/"sensor_inputs.json").write_text(json.dumps(inputs,separators=(",",":"))+"\n")
    tracks={}
    for name,scale,bias_error in [("clean",1.,0.),("perturbed",1.25,.015)]:
        states, intervals, sensor_states=replay(a.runtime_dir,inputs,measurements,captures,scale,bias_error)
        tracks[name]={"states":states,"intervals":intervals,"wheel_imu_poses":sensor_states}
        (a.output_dir/(name+"_replay.json")).write_text(json.dumps(tracks[name],indent=2)+"\n")
    # Deliberate loss of geometry: valid priors must not make missing depth valid.
    first=np.load(a.runtime_dir/f"rgbd_{captures[0]['step']:05d}.npz")
    e=optical_to_base(inputs["camera_opengl_to_base_row_matrices"]["depth"])
    missing=np.full_like(first["depth_optical_z_m"],np.nan)
    no_depth, missing_detail=verify_depth_motion(missing,missing,first["depth_K"],e,[.003,0.,0.],.1)
    points,normals=cloud(first["depth_optical_z_m"],first["depth_K"],e,4)
    normal_angle=np.arctan2(normals[:,1],normals[:,0]) % math.pi
    histogram,edges=np.histogram(normal_angle,bins=180,range=(0,math.pi))
    center=(edges[np.argmax(histogram)]+edges[np.argmax(histogram)+1])/2
    angular_error=abs((normal_angle-center+math.pi/2) % math.pi-math.pi/2)
    wall=angular_error<math.radians(1.)
    rank_detail=quality(points[wall],points[wall],normals[wall],np.zeros(3))
    wall_fit=fit_depth_se2_clouds(points[wall],points[wall],normals[wall],np.zeros(3))
    stale,stale_detail=verify_depth_motion(first["depth_optical_z_m"],first["depth_optical_z_m"],first["depth_K"],e,[0.,0.,0.],.6)
    legacy=json.loads((a.legacy_runtime_dir/"runtime.json").read_text())
    try:validate_captures(legacy["captures"]);legacy_rejected=False
    except ValueError as ex:legacy_rejected=True;legacy_reason=str(ex)
    # Evaluate after trajectories have been committed to disk.
    by_step={r["step"]:r for r in raw}
    target=[]
    for c in captures:
        row=by_step[c["step"]];q=row["root_quat_xyzw_eval_only"];x,y,z,w=q
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        target.append(matrix([*row["root_pos_w_eval_only"][:2],yaw]))
    actual=np.array([vector(np.linalg.inv(target[0])@t) for t in target])
    evaluations={}
    for name,track in tracks.items():
        accepted=[i for i in track["intervals"] if i["accepted"]]
        metrics={"accepted_intervals":len(accepted),"interval_count":len(track["intervals"]),
                 "accepted_ratio":len(accepted)/len(track["intervals"])}
        for method in ["fused","visual","wheel_imu"]:
            poses=np.array(track["wheel_imu_poses"] if method=="wheel_imu" else [s[method+"_local_pose"] for s in track["states"]])
            pe=np.linalg.norm(poses[:,:2]-actual[:,:2],axis=1)
            ye=abs(np.arctan2(np.sin(poses[:,2]-actual[:,2]),np.cos(poses[:,2]-actual[:,2])))
            metrics[method]={"position_max_m":float(pe.max()),"position_rmse_m":float(np.sqrt(np.mean(pe**2))),"yaw_max_rad":float(ye.max())}
        evaluations[name]=metrics
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"runtime_dir":str(a.runtime_dir),
        "scope":"offline motion corroboration on fresh native RGB-D, no new navigation",
        "camera_capture_count":len(report["captures"]),"used_capture_count":len(captures),"evaluations":evaluations,
        "fault_checks":{"missing_depth":{"rejected":no_depth is None,"detail":missing_detail},
                        "single_wall":{"rejected":wall_fit is None,"detail":rank_detail},
                        "stale_interval":{"rejected":stale is None,"detail":stale_detail},
                        "legacy_unverified_captures":{"rejected":legacy_rejected,"reason":locals().get("legacy_reason")}},
        "checks":{"clean_intervals_qualified":evaluations["clean"]["accepted_ratio"]>=.95,
                  "clean_motion_position":evaluations["clean"]["fused"]["position_max_m"]<.01,
                  "clean_motion_heading":evaluations["clean"]["fused"]["yaw_max_rad"]<math.radians(1.),
                  "missing_depth_rejected":no_depth is None,"single_wall_has_real_points":int(wall.sum())>=80,
                  "single_wall_rejected":wall_fit is None,
                  "stale_sensor_interval_rejected":stale is None,"old_capture_timing_rejected":legacy_rejected},
        "limitations":["Depth supplies metric motion; RGB appearance is saved but no RGB feature frontend is evaluated.",
            "Ideal depth and centimetre motions only; no hardware calibration, long-path drift or real-time claim.",
            "Perturbations are labeled sensitivity probes, not additional physical or navigation trials."]}
    result["all_checks_passed"]=all(result["checks"].values())
    (a.output_dir/"depth_motion.json").write_text(json.dumps(result,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    t=np.array([c["time_s"]-captures[0]["time_s"] for c in captures])
    for ax,(name,track) in zip(axes,tracks.items()):
        fused=np.array([s["fused_local_pose"] for s in track["states"]]);wheel=np.array(track["wheel_imu_poses"])
        ax.plot(t,1000*np.linalg.norm(fused[:,:2]-actual[:,:2],axis=1),label="depth + gyro + encoders")
        ax.plot(t,1000*np.linalg.norm(wheel[:,:2]-actual[:,:2],axis=1),label="gyro + encoders")
        ax.set(title=name,xlabel="Elapsed exposure time (s)",ylabel="Position error (mm)");ax.grid(alpha=.2);ax.legend()
    fig.savefig(a.output_dir/"depth_motion.png",dpi=150)
    for file in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/estimation/depth_motion.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/estimation/v17_depth_core.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/estimation/V17_DEPTH_PROVENANCE.json"]:shutil.copy2(file,a.output_dir/file.name)
    print(json.dumps(result,indent=2))
    return 0 if result["all_checks_passed"] else 2


if __name__=="__main__":raise SystemExit(main())
