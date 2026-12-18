"""Replay actual encoder/IMU observations, then compare with held-out simulator poses."""
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.estimation.wheel_imu import MotionMeasurement, WheelImuOdometry


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise RuntimeError("Use a new output directory")
    report=json.loads((a.run_dir/"runtime.json").read_text())
    if report["status"]!="passed":raise RuntimeError("Requires a passed primitive experiment")
    a.output_dir.mkdir(parents=True)
    config={"position_error_limit_m":.005,"yaw_error_limit_rad":math.radians(.5),
            "maximum_gap_s":2/120, "start":"last settled sample before first nonzero action",
            "wheel_radius_m":sum(report["wheel_geometry_from_usd"]["radii_m"])/2,
            "gyro_bias_rad_s":report["stationary_calibration"]["gyro_bias_body_rad_s"][2]}
    (a.output_dir/"protocol.json").write_text(json.dumps(config,indent=2)+"\n")
    rows=json.loads((a.run_dir/"motion_samples.json").read_text())
    origin=report["segments"][0]["start_step"]
    rows=[r for r in rows if r["step"]>=origin]
    measurements=[MotionMeasurement(r["time_s"],*r["joint_pos_rad"],r["imu_gyro_body_rad_s"][2]) for r in rows]
    # This persisted student input contains no world pose, orientation, velocity or requested action.
    (a.output_dir/"measurements.json").write_text(json.dumps([asdict(m) for m in measurements],separators=(",",":"))+"\n")
    estimator=WheelImuOdometry(config["wheel_radius_m"],config["gyro_bias_rad_s"],config["maximum_gap_s"])
    estimates=[asdict(estimator.update(m)) for m in measurements]
    (a.output_dir/"local_trajectory.json").write_text(json.dumps(estimates,separators=(",",":"))+"\n")
    # Evaluation starts only after the sensor-only trajectory has been finalized.
    position=np.array([r["root_pos_w_eval_only"][:2] for r in rows])
    x,y,z,w=np.array([r["root_quat_xyzw_eval_only"] for r in rows]).T
    heading=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    c,s=np.cos(heading[0]),np.sin(heading[0])
    actual=(position-position[0])@np.array([[c,-s],[s,c]])
    predicted=np.array([[e["x_m"],e["y_m"]] for e in estimates])
    pe=np.linalg.norm(predicted-actual,axis=1)
    ye=np.array([e["yaw_rad"] for e in estimates])-(heading-heading[0])
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"scope":"offline local dead-reckoning evaluation on six tiny real primitives",
        "input_run":str(a.run_dir),"input_motion_sha256":hashlib.sha256((a.run_dir/"motion_samples.json").read_bytes()).hexdigest(),
        "measurement_count":len(measurements),"position_max_error_m":float(pe.max()),
        "position_rmse_m":float(np.sqrt((pe**2).mean())),"yaw_max_error_rad":float(abs(ye).max()),
        "world_pose_supplied_to_estimator":False,"motion_commands_supplied_to_estimator":False,
        "new_physics_runs":0,"new_navigation_runs":0,
        "checks":{"finite_estimates":bool(np.isfinite(predicted).all()),
                  "bounded_position_error":bool(pe.max()<config["position_error_limit_m"]),
                  "bounded_heading_error":bool(abs(ye).max()<config["yaw_error_limit_rad"])},
        "limitations":["No RGB-D correction, slip detection, uncertainty calibration, absolute localization or long-path validation.",
                       "Only the PGS primitive experiment is evaluated; failed TGS motion is not reclassified."]}
    result["all_checks_passed"]=all(result["checks"].values())
    (a.output_dir/"odometry.json").write_text(json.dumps(result,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    axes[0].plot(1000*actual[:,0],1000*actual[:,1],label="body (evaluation only)")
    axes[0].plot(1000*predicted[:,0],1000*predicted[:,1],label="encoders + raw gyro")
    axes[0].set(xlabel="Local x (mm)",ylabel="Local y (mm)");axes[0].axis("equal");axes[0].legend()
    t=np.array([m.time_s-measurements[0].time_s for m in measurements])
    axes[1].plot(t,1000*pe,label="Position error (mm)")
    axes[1].plot(t,np.degrees(abs(ye)),label="Heading error (degrees)")
    axes[1].set_xlabel("Elapsed explicit-loop time (s)");axes[1].legend()
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle("Sensor-only local trajectory | short primitive diagnostic")
    fig.savefig(a.output_dir/"odometry.png",dpi=150)
    for f in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/estimation/wheel_imu.py"]:shutil.copy2(f,a.output_dir/f.name)
    print(json.dumps(result,indent=2))
    return 0 if result["all_checks_passed"] else 2


if __name__=="__main__":raise SystemExit(main())
