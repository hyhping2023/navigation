"""Independent, read-only evaluation of raw native primitive experiments."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def heading(q):
    x, y, z, w = np.asarray(q).T
    return np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def evaluate(run):
    report = json.loads((run/"runtime.json").read_text())
    protocol = json.loads((run/"protocol.json").read_text())
    rows = json.loads((run/"motion_samples.json").read_text())
    phases = []
    for name in dict.fromkeys(s["phase"] for s in rows):
        selected = [s for s in rows if s["phase"] == name]
        start_step = selected[0]["step"]
        before = rows[max(0, start_step-2)]
        after = selected[-1]
        h = heading([before["root_quat_xyzw_eval_only"], after["root_quat_xyzw_eval_only"]])
        displacement = np.array(after["root_pos_w_eval_only"])[:2]-np.array(before["root_pos_w_eval_only"])[:2]
        forward = displacement @ np.array([np.cos(h[0]), np.sin(h[0])])
        stat = {"name": name, "steps": len(selected), "duration_s": len(selected)*protocol["dt_s"],
                "encoder_distance_m": after["encoder_s_m"]-before["encoder_s_m"],
                "actual_forward_eval_only_m": float(forward),
                "encoder_yaw_rad": after["encoder_yaw_rad"]-before["encoder_yaw_rad"],
                "gyro_yaw_rad": after["gyro_yaw_rad"]-before["gyro_yaw_rad"],
                "actual_yaw_eval_only_rad": float(h[1]-h[0]),
                "max_abs_joint_velocity_rad_s": max(max(map(abs,s["joint_vel_rad_s"])) for s in selected),
                "last_60_max_abs_joint_velocity_rad_s": max(max(map(abs,s["joint_vel_rad_s"])) for s in selected[-60:])}
        if "contacts_tensor_eval_only" in after:
            forces = np.array([[body["floor_force_w_eval_only_N"][0] for body in s["contacts_tensor_eval_only"]] for s in selected])
            stat["last_60_mean_floor_force_z_N"] = forces[-60:, :, 2].mean(axis=0).tolist()
        phases.append(stat)
    times = [s["native_physics_time_after_s"]-s["native_physics_time_before_s"] for s in rows
             if s.get("native_physics_time_after_s") is not None and s.get("native_physics_time_before_s") is not None]
    log = run.with_suffix(".log").read_text(errors="replace")
    derived_status = report["status"]
    if derived_status == "stepping_motion" and "TypeError: Object of type bool is not JSON serializable" in log:
        derived_status = "serialization_failed_after_motion"
    return {"run_dir": str(run), "status": report["status"], "protocol": protocol,
            "derived_status_from_receipt_and_log": derived_status,
            "sample_count": len(rows), "explicit_step_seconds": len(rows)*protocol["dt_s"],
            "completed_segments": report["segments"], "phases": phases,
            "runtime_error": report.get("error"), "checks": report.get("checks", {}),
            "native_clock_delta_range_s": [min(times), max(times)] if times else None,
            "log_error_lines": [l for l in log.splitlines() if any(t in l for t in ["[Error]", "[Fatal]", "CUDA error"])],
            "source_integrity": all(hashlib.sha256((run/n).read_bytes()).hexdigest()==value
                for n,value in [("check_motion_runtime.py", report["source_sha256"]), ("protocol.json", report["protocol_sha256"])])}


def plot(run, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.loads((run/"motion_samples.json").read_text())
    if not rows:
        return
    t = np.array([s["time_s"] for s in rows])
    pos = np.array([s["root_pos_w_eval_only"] for s in rows])
    h = heading([s["root_quat_xyzw_eval_only"] for s in rows])
    delta = np.diff(pos[:, :2], axis=0)
    actual = np.r_[0., np.cumsum((delta*np.column_stack([np.cos(h[:-1]),np.sin(h[:-1])])).sum(axis=1))]
    enc = np.array([s["encoder_s_m"] for s in rows])
    gy = np.array([s["gyro_yaw_rad"] for s in rows])
    ey = np.array([s["encoder_yaw_rad"] for s in rows])
    targets = np.array([s["wheel_targets_rad_s"] for s in rows])
    wheels = np.array([s["joint_vel_rad_s"] for s in rows])
    fig, axes = plt.subplots(4,1,figsize=(11,10),sharex=True,layout="constrained")
    axes[0].plot(t, 1000*(enc-enc[0]), label="wheel encoders")
    axes[0].plot(t, 1000*actual, label="body motion (evaluation only)")
    axes[0].set_ylabel("Signed distance (mm)"); axes[0].legend()
    axes[1].plot(t,np.degrees(gy-gy[0]),label="IMU gyro integral")
    axes[1].plot(t,np.degrees(ey-ey[0]),label="wheel encoders")
    axes[1].plot(t,np.degrees(h-h[0]),label="body yaw (evaluation only)")
    axes[1].set_ylabel("Yaw change (degrees)");axes[1].legend()
    for i, name in enumerate(["left", "right"]):
        axes[2].plot(t,targets[:,i],label=name+" command",alpha=.8)
        axes[2].plot(t,wheels[:,i],label=name+" feedback",alpha=.65)
    axes[2].set_ylabel("Wheel speed (rad/s)");axes[2].legend(ncol=2)
    if "contacts_tensor_eval_only" in rows[0]:
        f=np.array([[body["floor_force_w_eval_only_N"][0][2] for body in s["contacts_tensor_eval_only"]] for s in rows])
        for i,name in enumerate(["base/supports", "left wheel", "right wheel"]):axes[3].plot(t,f[:,i],label=name)
        axes[3].set_ylabel("Floor force z (N)");axes[3].legend()
    else:
        axes[3].text(.02,.5,"No contact tensor was collected in this attempt",transform=axes[3].transAxes)
    for ax in axes:
        ax.grid(alpha=.2)
        previous = rows[0]["phase"]
        for row in rows[1:]:
            if row["phase"]!=previous:
                ax.axvline(row["time_s"],color="grey",alpha=.2,lw=.7)
                previous=row["phase"]
    axes[-1].set_xlabel("Explicit physics-loop time (s)")
    fig.suptitle(run.name+" | raw measurements, not navigation results")
    fig.savefig(output,dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",action="append",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    if a.output_dir.exists():raise RuntimeError("Use a new analysis directory")
    a.output_dir.mkdir(parents=True)
    shutil.copy2(__file__,a.output_dir/Path(__file__).name)
    results=[]
    for run in a.run_dir:
        result=evaluate(run)
        plot(run,a.output_dir/(run.name+".png"))
        results.append(result)
    report={"created_utc":datetime.now(timezone.utc).isoformat(),
            "scope":"offline evaluation of actual wheel experiments; no new simulation or policy inputs",
            "attempts":results}
    (a.output_dir/"analysis.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"attempts":len(results),"source_integrity":all(r["source_integrity"] for r in results),
                      "statuses":[r["status"] for r in results]},indent=2))


if __name__=="__main__":main()
