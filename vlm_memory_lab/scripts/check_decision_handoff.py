"""Exercise proposal revalidation and target measurement rejection boundaries."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.control.proposal_commit import admit_proposal
from vlm_memory_lab.control.segment_contract import ObservationKey
from vlm_memory_lab.control.motion_gate import LatchedMotionGate,MotionLease
from vlm_memory_lab.estimation.depth_motion import optical_to_base
from vlm_memory_lab.geometry.target_surface import measure_front_edge,projected_depth_points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir",type=Path,required=True);p.add_argument("--target-report",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--background-runtime-dir",type=Path)
    a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
    source=ObservationKey("episode","goal",0,1,10);current=replace(source,observation_id=2,map_version=11)
    proposal={"observation_id":1,"skill":"translate","arrival_claim":False}
    args=dict(source_time_s=1.,now_s=1.1,pose_delta_m=0.,yaw_delta_rad=0.,stopped=True,
        pose_consistent=True,target_valid=True,geometry_supported=True)
    checks={};cases=[]
    def case(name,expected,pp=proposal,ss=source,cc=current,**changes):
        result=admit_proposal(pp,ss,cc,**dict(args,**changes));cases.append({"name":name,"admitted":result[0],"reason":result[1]})
        checks[name]=result[0] is expected
    case("fresh_stationary_proposal_admitted_only_as_proposal",True)
    case("wrong_source_observation_rejected",False,pp=dict(proposal,observation_id=3))
    case("goal_epoch_change_rejected",False,cc=replace(current,goal_epoch=1))
    case("episode_change_rejected",False,cc=replace(current,episode_id="other"))
    case("target_change_rejected",False,cc=replace(current,goal_id="other"))
    case("old_map_version_rejected",False,cc=replace(current,map_version=9))
    case("same_observation_not_revalidation",False,cc=source)
    case("continuous_time_wait_expires_proposal",False,now_s=5.)
    case("future_source_rejected",False,source_time_s=1.2)
    case("motion_during_wait_rejected",False,pose_delta_m=.0021)
    case("rotation_during_wait_rejected",False,yaw_delta_rad=.0031)
    case("not_stopped_rejected",False,stopped=False)
    case("pose_fault_rejected",False,pose_consistent=False)
    case("missing_target_metric_rejected",False,target_valid=False)
    case("missing_full_body_geometry_rejected",False,geometry_supported=False)
    case("distance_is_not_arrival",False,pp=dict(proposal,skill="mark_arrived",arrival_claim=True))
    case("unknown_skill_rejected",False,pp=dict(proposal,skill="navigate_to"))
    for sign,name in [(1,"forward"),(-1,"reverse")]:
        lease=MotionLease(name,"anchor",1,2,True,False,.03*sign,0,.5)
        v,w,event=LatchedMotionGate().filter(name,.03*sign,0,1.1,anchor_id="anchor",tracking_valid=True,lease=lease)
        checks[name+"_still_requires_calibrated_general_authority"]=v==w==0 and event["reason"]=="uncalibrated_evidence_budgets"
    rt=json.loads((a.runtime_dir/"runtime.json").read_text());target=json.loads(a.target_report.read_text())
    f=np.load(a.runtime_dir/"rgbd_00252.npz")
    ed=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["depth"])
    er=optical_to_base(rt["camera_opengl_to_base_row_matrices"]["rgb"])
    def measure(depth,roi=target["parsed"]["front_edge_roi_xyxy"]):
        return measure_front_edge(depth,f["depth_K"],f["rgb_K"],ed,er,f["rgb"].shape,roi,rt["collision_bounds_from_current_usd"],frame_id=21,observed_s=2.1)
    measured=measure(f["depth_optical_z_m"])
    checks["actual_semantic_front_rim_still_measured"]=measured["valid"]
    checks["all_missing_depth_is_not_metric"]=not measure(np.full_like(f["depth_optical_z_m"],np.nan))["valid"]
    checks["floor_region_cannot_be_called_front_rim"]=not measure(f["depth_optical_z_m"],[.3,.8,.7,.98])["valid"]
    background=None
    if a.background_runtime_dir:
        actual=json.loads((a.background_runtime_dir/"runtime.json").read_text())
        bad_ground=actual["current_view_grounding"]
        frame_id=bad_ground["source_frame"]["frame_id"]
        c=next(c for c in actual["captures"] if c["depth_frame"]==[frame_id])
        frame=np.load(a.background_runtime_dir/f"rgbd_{c['step']:05d}.npz")
        background=measure_front_edge(frame["depth_optical_z_m"],frame["depth_K"],frame["rgb_K"],ed,er,frame["rgb"].shape,
            bad_ground["parsed"]["front_edge_roi_xyxy"],actual["collision_bounds_from_current_usd"],frame_id=frame_id,observed_s=c["time_s"])
        checks["actual_native_background_ROI_rejected"]=not background["valid"] and background["reason"]=="foreground_above_ROI_contradicts_front_rim"
    points,uv=projected_depth_points(f["depth_optical_z_m"],f["depth_K"],f["rgb_K"],ed,er,f["rgb"].shape)
    pixel=np.floor(uv+.5).astype(int)
    checks["projected_RGB_pixels_have_single_nearest_return"]=len(np.unique(pixel[:,1]*640+pixel[:,0]))==len(points)
    bad=0
    for roi in [[0,0,1.1,1],[0,.5,1,.4],[0,0,float("nan"),1]]:
        try:measure(f["depth_optical_z_m"],roi)
        except ValueError:bad+=1
    checks["invalid_semantic_regions_rejected"]=bad==3
    result={"scope":"offline proposal revalidation and target-measurement contracts, not motion",
        "checks":checks,"all_checks_passed":all(checks.values()),"proposal_cases":cases,"latest_target_measurement":measured,
        "actual_background_failure_replay":background,"physical_actions_executed":0,"general_motor_authority":False}
    (a.output_dir/"handoff.json").write_text(json.dumps(result,indent=2)+"\n")
    for path in [Path(__file__),ROOT/"vlm_memory_lab/src/vlm_memory_lab/control/proposal_commit.py",ROOT/"vlm_memory_lab/src/vlm_memory_lab/geometry/target_surface.py"]:shutil.copy2(path,a.output_dir/path.name)
    print(json.dumps(result,indent=2));return 0 if result["all_checks_passed"] else 2


if __name__=="__main__":raise SystemExit(main())
