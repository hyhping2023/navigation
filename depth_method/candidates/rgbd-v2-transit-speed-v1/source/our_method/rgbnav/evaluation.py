"""Frozen split manifests and actual physical trajectory metrics, with no policy inputs."""

from __future__ import annotations
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from .contracts import load_config
from .dataset import canonical_split
from .rendering import render_settings

STATE_COLUMNS=("physics_step","time_s","x_m","y_m","z_m","qw","qx","qy","qz",
    "vx_world_m_s","vy_world_m_s","vz_world_m_s","wx_world_rad_s","wy_world_rad_s","wz_world_rad_s",
    "left_joint_rad","right_joint_rad","left_joint_rad_s","right_joint_rad_s","applied_v_m_s","applied_w_rad_s")


def read_json(path): return json.loads(Path(path).read_text())


def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    temporary.replace(path)


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def yaw(q):
    q=np.asarray(q)
    return np.arctan2(2*(q[...,0]*q[...,3]+q[...,1]*q[...,2]),1-2*(q[...,2]**2+q[...,3]**2))


def wrap(angle): return np.arctan2(np.sin(angle),np.cos(angle))


def initial_state_errors(actual,expected):
    actual,expected=np.asarray(actual),np.asarray(expected)
    a,b=actual[5:9],expected[5:9]
    result={"position_m":float(np.linalg.norm(actual[2:5]-expected[2:5])),
        "orientation_rad":float(2*np.arccos(np.clip(abs(np.dot(a/np.linalg.norm(a),b/np.linalg.norm(b))),0,1))),
        "velocity_max_abs":float(np.max(abs(actual[9:15]-expected[9:15]))),
        "joint_position_max_abs":float(np.max(abs(actual[15:17]-expected[15:17]))),
        "joint_velocity_max_abs":float(np.max(abs(actual[17:19]-expected[17:19]))),
        "previous_command_max_abs":float(np.max(abs(actual[19:21]-expected[19:21])))}
    result["passed"]=(result["position_m"]<=1e-5 and result["orientation_rad"]<=1e-4 and all(
        value<=1e-5 for key,value in result.items() if key not in ("position_m","orientation_rad")))
    return result


def compare_trajectories(states,reference):
    for values in (states,reference):
        if values.ndim!=2 or values.shape[1]!=21 or not len(values) or not np.isfinite(values).all() or np.any(np.diff(values[:,1])<=0):
            raise ValueError("Invalid actual physical state trace")
    horizon=min(states[-1,1],reference[-1,1])
    selected=states[::12]; selected=selected[selected[:,1]<=horizon+1e-9]
    times=selected[:,1]
    xy=np.column_stack([np.interp(times,reference[:,1],reference[:,axis]) for axis in (2,3)])
    error=np.linalg.norm(selected[:,2:4]-xy,axis=1)
    heading=abs(wrap(yaw(selected[:,5:9])-np.interp(times,reference[:,1],np.unwrap(yaw(reference[:,5:9])))))
    return {"common_time_ade_m":float(error.mean()),"common_time_position_rmse_m":float(np.sqrt(np.mean(error**2))),
        "common_time_heading_mae_rad":float(heading.mean()),"common_time_horizon_s":float(horizon),
        "reference_time_coverage":float(min(1.,horizon/max(reference[-1,1],1e-9))),
        "terminal_endpoint_difference_m":float(np.linalg.norm(states[-1,2:4]-reference[-1,2:4])),
        "path_length_m":float(np.linalg.norm(np.diff(states[:,2:4],axis=0),axis=1).sum()),
        "expert_path_length_m":float(np.linalg.norm(np.diff(reference[:,2:4],axis=0),axis=1).sum())},np.column_stack((times,selected[:,2:4],xy,error,heading))


def classify_stop(*,stopped,collision,unstable,position_error,heading_error,target_visible,speed,angular_speed,protocol):
    if collision: return "collision"
    if unstable: return "unstable"
    if not stopped: return "timeout"
    if position_error>protocol["position_tolerance_m"] or heading_error>protocol["heading_tolerance_rad"]: return "stopped_off_goal"
    if not target_visible: return "stopped_target_not_visible"
    if speed>=.02 or angular_speed>=.05: return "stop_not_settled"
    return "success"


def export_csv(path,values,columns=STATE_COLUMNS):
    with Path(path).open("w",newline="") as stream:
        writer=csv.writer(stream); writer.writerow(columns); writer.writerows(values.tolist())


def motion_statistics(states):
    if len(states)<2: return {"stationary_rotation_s":0.,"longest_stationary_rotation_s":0.,"absolute_yaw_travel_rad":0.}
    dt=np.diff(states[:,1])
    spinning=(np.linalg.norm(states[:-1,9:11],axis=1)<.03)&(abs(states[:-1,14])>.10)
    longest=current=0.
    for active,duration in zip(spinning,dt):
        current=current+duration if active else 0.
        longest=max(longest,current)
    return {"stationary_rotation_s":float(dt[spinning].sum()),"longest_stationary_rotation_s":float(longest),
        "absolute_yaw_travel_rad":float(abs(wrap(np.diff(yaw(states[:,5:9])))).sum())}


def prepare(output: Path,split="val",config_path=None,limit=None,max_seconds=120.,case_ids=None,development=False):
    if development and (not case_ids or not 0. < max_seconds <= 120.):
        raise ValueError('Development replay requires explicit case IDs and a bounded positive duration')
    split=canonical_split(split)
    config=load_config(config_path); batch=Path(config["dataset"]["batch"])
    source=read_json(batch/"manifest.json")
    if source["action_contract"]!="differential_six_v1": raise ValueError("Not the six-token RGB batch")
    root=Path(__file__).resolve().parents[1]
    output=output.resolve()
    if output.exists() and any(output.iterdir()): raise ValueError("Evaluation output must be new or empty")
    output.mkdir(parents=True,exist_ok=True)
    cases=[]
    for marker in sorted((batch/"physics").glob("n*/task_*/complete.json")):
        receipt=read_json(marker)
        if not receipt["accepted"]: continue
        episode=read_json(marker.parent/"episode.json")
        if episode["task"]["split"]!=split: continue
        trajectory=marker.parent/"trajectory.npz"
        states=np.load(trajectory,allow_pickle=False)["states"]
        if not np.isfinite(states).all() or states.shape[1]!=21: raise ValueError("Invalid reference physical states")
        cases.append({"id":episode["id"],"task":episode["task"],"initial_state":states[0].tolist(),
            "reference_trajectory":str(trajectory),"reference_sha256":sha256(trajectory),
            "reference_duration_s":float(states[-1,1])})
    all_cases=len(cases)
    if case_ids:
        if len(set(case_ids)) != len(case_ids) or not set(case_ids) <= {c["id"] for c in cases}:
            raise ValueError("Case IDs must be unique accepted episodes in the selected split")
        cases=[next(c for c in cases if c["id"]==key) for key in case_ids]
    if limit: cases=cases[:limit]
    if not cases: raise ValueError("No committed expert-success cases in selected split")
    sources={str(p.relative_to(root)):sha256(p) for p in sorted((root/"rgbnav").rglob("*.py")) if
        not any(part in ("outputs","run","weights","__pycache__") for part in p.relative_to(root/"rgbnav").parts)}
    subset = len(cases)!=all_cases or max_seconds!=120.
    manifest={"schema_version":1,"implementation":config.get("implementation","our_method_rgb_v2"),"split":split,
        "subset":subset,
        "purpose":"development_replay" if development else (("test_subset" if split=="test_same_layout" else "smoke") if subset else "full_split"),
        "source_split_cases":all_cases,"source_batch":str(batch),
        "case_selection":{"explicit_ids":case_ids,"default_order":"ascending accepted episode ID",
                          "selected_ids":[case["id"] for case in cases]},
        "workspace":"/home/ubuntu/hyh/navigation/legacy_navigation","adapter_config":config,
        "categories":list(config["categories"]),"calibration":read_json(batch/"tasks.json")["camera_calibration"],
        "rendering":render_settings(config),
        "source_scene_hashes":source["source_scene_hashes"],"evaluation_source_sha256":sources,
        "model_revisions":{"depth":config["geometry"]["depth_revision"],"sam31":config["perception"]["revision"],
            **({"semantic_model":config["semantics"]["model"],"semantic_revision":config["semantics"]["revision"]} if "semantics" in config else {})},
        "weight_receipts":{"sam31":sha256(root/"rgbnav/weights/sam3.1/download_receipt.json")},
        "protocol":{"physics_hz":120,"control_hz":30,"policy_hz":10,"max_episode_seconds":max_seconds,
            "stop_settle_seconds":.6,"startup_hold_seconds":.3,"position_tolerance_m":.08,
            "heading_tolerance_rad":.12,"target_min_pixels_320":25,
            "max_command_delta_per_control":config["execution"]["max_command_delta_per_control"],"automatic_retries":0,"oracle_used_for_control":False,
            "control_protocol":config["action_contract"],"reference_action_contract":source["action_contract"],
            "speed_limits":{"v_m_s":config["execution"]["linear_speed_m_s"],"w_rad_s":config["execution"]["angular_speed_rad_s"]},
            "sensor_depth_enabled":False,"policy_inputs":["RGB","target category","timestamp"] if config["action_contract"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1") else ["RGB","target category","previous action token"],
            "actuator_feedback":"Physical speed only for braking; never sent to the policy/planner"},
        "scope":"One fixed kitchen; original spatial-family splits; subset/smoke results are not full test results.","cases":cases}
    if config.get('lidar',{}).get('enabled'):
        mask=config['lidar']['self_occlusion_file']
        manifest['evaluation_source_sha256'][mask]=sha256(root/mask)
        manifest['protocol'].update(policy_inputs=['RGB','target category','timestamp','C1 local laser points','laser timestamp'],
            sensor_modalities=['RGB','simulated 2D LiDAR'],actuator_feedback='Physical speed only for execution braking; no world pose/velocity sent to policy')
        manifest['scope']+=' V7 RGB+LiDAR; custom C1-like PhysX scan with static CAD self occlusion, not a certified hardware twin.'
    write_json(output/"manifest.json",manifest)
    write_json(output/"config.json",config)
    write_json(output/"status.json",{"phase":"prepared","expected_episodes":len(cases)})
    return manifest


def summarize(evaluation):
    evaluation=Path(evaluation); manifest=read_json(evaluation/"manifest.json")
    results=[]
    for case in manifest["cases"]:
        folder=evaluation/"episodes"/case["id"]
        if not (folder/"complete.json").exists(): continue
        marker=read_json(folder/"complete.json")
        for name,expected in marker["sha256"].items():
            if sha256(folder/name)!=expected: raise ValueError("Committed evaluation checksum changed")
        result=read_json(folder/"result.json")
        if not result["initial_state_agreement"]["passed"] or result["robot_pose_written_during_execution"]:
            raise ValueError("Invalid physical evaluation")
        results.append(result)
    complete=len(results)==len(manifest["cases"])
    outcome=Counter(r["outcome"] for r in results)
    summary={"status":"completed" if complete else "incomplete","split":manifest["split"],"subset":manifest["subset"],
        "completed_episodes":len(results),"expected_episodes":len(manifest["cases"]),"outcomes":dict(outcome),
        "success_rate":outcome["success"]/len(results) if complete else None,
        "mean_spl":float(np.mean([r["spl"] for r in results])) if complete else None,
        "collision_rate":outcome["collision"]/len(results) if complete else None,
        "oracle_used_for_control":False,"scope":manifest["scope"],"results":results}
    write_json(evaluation/"summary.json",summary)
    return summary
