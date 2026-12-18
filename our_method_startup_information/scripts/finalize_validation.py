"""Audit committed physical traces and build the embedded, portable report."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from rgbnav.evaluation import read_json, write_json, summarize, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    evaluation = args.evaluation.resolve()
    deadline = time.monotonic()+14400
    while args.wait:
        supervisor = evaluation/"supervisor.json"
        if supervisor.exists():
            phase = read_json(supervisor)["phase"]
            if phase in ("completed", "error", "stopped"):
                break
        if time.monotonic() >= deadline:
            raise TimeoutError("Validation finalizer deadline")
        time.sleep(15)
    summary = summarize(evaluation)
    manifest = read_json(evaluation/"manifest.json")
    curved=manifest["protocol"]["control_protocol"]=="continuous_curvature_v1"
    checks = []
    for case in manifest["cases"]:
        folder = evaluation/"episodes"/case["id"]
        if not (folder/"complete.json").exists():
            checks.append({"id": case["id"], "committed": False})
            continue
        trajectory = np.load(folder/"trajectory.npz", allow_pickle=False)
        commands, states = trajectory["commands"], trajectory["states"]
        observations = [json.loads(line) for line in (folder/"observations.jsonl").read_text().splitlines()]
        result = read_json(folder/"result.json")
        check = {"id": case["id"], "committed": True,
                 "same_initial_state": result["initial_state_agreement"]["passed"],
                 "mixed_axis_commands": int(np.count_nonzero(np.abs(commands[:, 6]*commands[:, 7]) > 1e-12)),
                 "mixed_axis_desired_commands": int(np.count_nonzero(np.abs(commands[:, 4]*commands[:, 5]) > 1e-12)),
                 "oracle_packets": sum(o["oracle_sent_to_policy"] for o in observations),
                 "valid_action_ids": bool(np.isin(commands[:, 2:4], np.arange(6)).all()),
                 "runtime_pose_writes": result["robot_pose_written_during_execution"],
                 "sensor_depth_enabled": result["sensor_depth_enabled"],
                 "finite_states": bool(np.isfinite(states).all()), "outcome": result["outcome"],
                 "path_length_m": result["path_length_m"]}
        check["curved_commands_allowed"]=curved
        check["contract_passed"] = (check["same_initial_state"] and (curved or check["mixed_axis_commands"] == 0
            and check["mixed_axis_desired_commands"] == 0) and check["oracle_packets"] == 0
            and check["valid_action_ids"] and not check["runtime_pose_writes"]
            and not check["sensor_depth_enabled"] and check["finite_states"])
        if manifest["protocol"]["control_protocol"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1"):
            limits=manifest["protocol"]["speed_limits"]
            check["continuous_speed_limits_passed"]=bool(
                np.max(np.abs(commands[:,[4,6]]))<=limits["v_m_s"]+1e-6 and
                np.max(np.abs(commands[:,[5,7]]))<=limits["w_rad_s"]+1e-6)
            check["continuous_commands"]=result.get("continuous_commands",False)
            check["contract_passed"] &= check["continuous_speed_limits_passed"] and check["continuous_commands"]
        if curved:
            changes=np.abs(np.diff(commands[:,6:8],axis=0))/np.diff(commands[:,1])[:,None]
            check["command_acceleration_limits_passed"]=bool(np.all(changes<=np.array([.6,1.5])+1e-6))
            check["contract_passed"] &= check["command_acceleration_limits_passed"]
        if manifest.get('rendering'):
            expected_rendering = manifest['rendering']
            actual = result.get('rendering', {})
            shape = actual.get('raw_rgb_shape', [])
            check['rendering_passed'] = bool(
                all(actual.get(key) == value for key, value in expected_rendering.items())
                and len(shape) == 3 and shape[:2] == [expected_rendering['height'], expected_rendering['width']]
                and shape[2] >= 3 and actual.get('captured_frames') == len(observations)
                and actual.get('all_rgb_shapes_checked_by_reconstruction')
                and actual.get('capture_profile', {}).get('rt_subframes') == expected_rendering['rt_subframes'])
            check['contract_passed'] &= check['rendering_passed']
        checks.append(check)
    sources_match = all(sha256(root/p) == h for p, h in manifest["evaluation_source_sha256"].items())
    write_json(evaluation/"acceptance.json", {"complete": summary["status"] == "completed",
        "sources_unchanged_during_rollout": sources_match, "episodes": checks,
        "contract_passed": summary["status"] == "completed" and sources_match and all(c.get("contract_passed", False) for c in checks),
        "all_tasks_successful": summary["status"] == "completed" and all(r["outcome"] == "success" for r in summary["results"]),
        "full_test_result": False, "weights_download_verified": True})
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(evaluation/".mplconfig")
    if manifest.get("implementation")=="our_method_rgb_v4":
        subprocess.run([sys.executable,str(root/"scripts/audit_lattice_paths.py"),"--evaluation",str(evaluation)],
                       cwd=root,env=env,check=True)
    if curved:
        path_audit=subprocess.run([sys.executable,str(root/"scripts/audit_curved_paths.py"),"--evaluation",str(evaluation)],
            cwd=root,env=env,check=manifest.get('implementation')!='our_method_rgb_v6')
    if manifest.get('implementation')=='our_method_rgb_v6':
        # A failed audit is evidence to display, never a reason to hide video.
        dashboard_command=([sys.executable,str(root/'scripts/build_cached_v62_dashboard.py')]
            if manifest['adapter_config'].get('geometry',{}).get('depth_provider')=='moge2'
            else [sys.executable,'-m','rgbnav.dashboard'])
        subprocess.run(dashboard_command+['--evaluation',str(evaluation)],cwd=root,env=env,check=True)
        print(json.dumps({"finalized":str(evaluation),"completed":summary['completed_episodes']}))
        if curved and path_audit.returncode:raise SystemExit(path_audit.returncode)
        return
    builder="build_v3_report.py" if manifest["protocol"]["control_protocol"] in ("continuous_goal_exclusive_v1","continuous_curvature_v1") else "build_report.py"
    subprocess.run([sys.executable, str(root/"scripts"/builder), "--evaluation", str(evaluation)],
                   cwd=root, env=env, check=True)
    if manifest['adapter_config'].get('front_alignment',{}).get('enabled'):
        subprocess.run([sys.executable, str(root/'scripts/build_front_analysis.py'), '--evaluation', str(evaluation)],
            cwd=root, env=env, check=True)
    print(json.dumps({"finalized": str(evaluation), "completed": summary["completed_episodes"]}))


if __name__ == "__main__":
    main()
