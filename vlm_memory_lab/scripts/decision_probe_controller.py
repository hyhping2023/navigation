"""Measured sensor context for the explicitly privileged stopped-start probe."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"vlm_memory_lab/src"))
from vlm_memory_lab.control.proposal_commit import admit_proposal
from vlm_memory_lab.control.proposal_prompt import proposal_prompt
from vlm_memory_lab.control.segment_contract import ObservationKey
from vlm_memory_lab.estimation.wheel_imu import MotionMeasurement,WheelImuOdometry
from vlm_memory_lab.estimation.depth_motion import matrix,optical_to_base,vector,verify_depth_motion
from vlm_memory_lab.estimation.pose_consistency import PoseConsistencyMonitor,PoseBudgetGatedCover
from vlm_memory_lab.geometry.initial_cover import FixedInitialClearance,InitialDepthCover
from vlm_memory_lab.geometry.selective_volume import SelectiveFreeVolumeMemory
from vlm_memory_lab.geometry.primitive_envelope import PrimitiveEnvelopeGuard
from vlm_memory_lab.geometry.target_surface import measure_front_edge
from vlm_memory_lab.geometry.free_volume import local_from_base
from vlm_memory_lab.geometry.v17_pixel_volume import transform
from check_target_surface import request,parse_json


class DecisionProbeController:
    def __init__(self,report,out,queue,target_report):
        target=json.loads(target_report.read_text())
        if not target["all_checks_passed"]:raise ValueError("semantic_region_not_available")
        self.roi=target["parsed"]["front_edge_roi_xyxy"]
        self.report,self.out,self.queue=report,out,queue
        self.ed=optical_to_base(report["camera_opengl_to_base_row_matrices"]["depth"])
        self.er=optical_to_base(report["camera_opengl_to_base_row_matrices"]["rgb"])
        self.odom=WheelImuOdometry(np.mean(report["wheel_geometry_from_usd"]["radii_m"]),
            report["stationary_calibration"]["gyro_bias_body_rad_s"][2],2/120)
        self.anchor="vlm_fixed_start_measured_anchor";self.memory=None;self.monitor=None
        self.reference=None;self.reference_sensor=None;self.reference_visual=None;self.visual=np.zeros(3)
        self.pose=None;self.frame=None;self.observation_id=0;self.frames=[];self.last_feedback=None
        self.guard=PrimitiveEnvelopeGuard(report["collision_bounds_from_current_usd"])
        self.events=[]
        self.occupied_history=[]

    def ground_current_view(self):
        from check_target_candidates import select_candidate
        record=select_candidate(self.latest_data,self.ed,self.er,self.report["collision_bounds_from_current_usd"],
            self.frame["frame_id"],self.frame["observed_s"],self.queue,f"{self.out.name}_target_candidates",self.out)
        self.roi=record["selected"]["rgb_roi_normalized"]
        return {"source_frame":dict(self.frame),"candidate_selection":record,"model_calls":1,
            "parsed":{"visible":True,"front_edge_roi_xyxy":self.roi},"measurement":record["selected"]["measurement"],
            "scope":"VLM selects a measured image candidate; no coordinate regression or target-map input"}

    def sensor(self,row,capture=None):
        pose=self.odom.update(MotionMeasurement(row["time_s"],*row["joint_pos_rad"],row["imu_gyro_body_rad_s"][2]))
        self.pose=np.array([pose.x_m,pose.y_m,pose.yaw_rad])
        if capture is None:return
        data=np.load(self.out/f"rgbd_{row['step']:05d}.npz")
        self.latest_data=data
        frame_id=capture["depth_frame"][0];now=row["time_s"]
        if self.memory is None:
            self.memory=SelectiveFreeVolumeMemory(self.anchor,data["depth_K"],self.ed)
            self.monitor=PoseConsistencyMonitor(self.anchor,on_fault=self.memory.invalidate)
            self.monitor.update(self.pose,self.visual,now,frame_id,anchor_id=self.anchor,depth_geometry_qualified=False,anchor_only=True)
            prior=FixedInitialClearance(self.anchor,"explicit_native_fixed_disk",now,now+15,(0,0),.5,(.02,1.15),.005,.35,.1)
            self.cover=PoseBudgetGatedCover(InitialDepthCover(self.memory,prior),self.monitor)
            valid=True;diagnostic={"reason":"anchor_only"}
        else:
            prior=vector(np.linalg.inv(matrix(self.reference_sensor))@matrix(self.pose))
            delta,diagnostic=verify_depth_motion(self.reference,data["depth_optical_z_m"],data["depth_K"],self.ed,
                prior,now-self.reference_time)
            valid=delta is not None
            if valid:self.visual=vector(matrix(self.reference_visual)@matrix(diagnostic["visual_delta"]))
            self.monitor.update(self.pose,self.visual,now,frame_id,anchor_id=self.anchor,depth_geometry_qualified=valid)
        self.memory.add(data["depth_optical_z_m"],self.pose,now,frame_id,anchor_id=self.anchor,tracking_valid=valid)
        self.cover.cover.record_pose(self.pose,now,frame_id)
        z=data["depth_optical_z_m"];yy,xx=np.nonzero(np.isfinite(z)&(z>=.25)&(z<=2.88))
        zz=z[yy,xx];k=data["depth_K"]
        returns=transform(np.column_stack(((xx-k[0,2])*zz/k[0,0],(yy-k[1,2])*zz/k[1,1],zz)),self.ed)
        keep=returns[:,2]>.02
        for _,lo,hi in self.guard.boxes:keep &= ~((returns>=lo-.005)&(returns<=hi+.005)).all(1)
        occupied=transform(returns[keep],local_from_base(self.pose))
        self.cover.cover.veto_initial_prior(occupied,now,frame_id)
        self.occupied_history=[(t,q) for t,q in self.occupied_history if now-t<=3.]
        self.occupied_history.append((now,occupied))
        if self.reference is None or valid and now-self.reference_time>=.4-1e-8:
            self.reference=data["depth_optical_z_m"].copy();self.reference_sensor=self.pose.copy();self.reference_visual=self.visual.copy();self.reference_time=now
        target=measure_front_edge(data["depth_optical_z_m"],data["depth_K"],data["rgb_K"],self.ed,self.er,data["rgb"].shape,
            self.roi,self.report["collision_bounds_from_current_usd"],frame_id=frame_id,observed_s=now)
        image=self.out/f"rgb_frame_{frame_id:04d}.png";Image.fromarray(data["rgb"]).save(image)
        self.frame={"frame_id":frame_id,"observed_s":now,"image_path":str(image),"target":target,"pose":self.pose.tolist()}
        self.frames.append(self.frame);self.events.append({"frame_id":frame_id,"time_s":now,"pose":self.pose.tolist(),
            "depth_registration":diagnostic,"pose_consistency":self.monitor.snapshot(now),"target":target})

    def context(self,turn):
        self.observation_id+=1
        key=ObservationKey("vlm_fixed_start_functional_probe","cutting_board_worktable",0,self.observation_id,len(self.frames))
        target=self.frame["target"];now=self.frame["observed_s"]
        ctx={"observation_id":key.observation_id,"phase":"approach","goal_id":key.goal_id,
            "goal":"Approach the cutting-board worktable, face its front; later arrival and retreat require separate decisions.",
            "desired_front_clearance_band_m":[.2,.3],"desired_face_normal_yaw_abs_max_rad":.05,
            "target_relative_measurement":target,"arrival_conditions_satisfied":False,
            "arrival_false_does_not_prohibit_approach":True,"pose_consistency":self.monitor.snapshot(now),
            "last_action_feedback":self.last_feedback,"simulation_time_s":now,
            "clock_mode":"static_room_functional_pause_while_stopped; not continuous time",
            "diagnostic_motion_authority":"separate fixed-start PhysX certificate, containment and low-speed limits; not calibrated depth permission",
            "maximum_execution_segment_s":.2,"unused_requested_distance_is_not_queued":True,
            "general_depth_motor_permission":False,"target_identity_and_metric_bounds_not_certified":True}
        options=[]
        for name,v,w in [("forward",.03,0),("reverse",-.03,0),("left",0,.1),("right",0,-.1)]:
            result=self.guard.assess(self.pose,v,w,.2,
                lambda vertices,horizon:self.cover.prove(vertices,now,horizon_s=horizon,anchor_id=self.anchor,static_scene=True,
                    query_origin_xy=self.pose[:2],query_position_budget_m=.01,query_yaw_budget_rad=.01),
                support_valid=True,tracking_valid=ctx["pose_consistency"]["consistent"],
                occupied_points=np.concatenate([p for _,p in self.occupied_history]))
            options.append({"direction":name,"nominal_geometry_supported":result["geometry_supported"],"reason":result["reason"]})
        ctx["current_short_segment_geometry_checks"]=options
        return key,ctx

    def proposal(self,key,ctx,turn):
        images=[Path(self.frames[0]["image_path"]),Path(self.frame["image_path"])]
        payload=proposal_prompt(ctx,self.frames[0]["frame_id"],self.frame["frame_id"])
        response=request(self.queue,f"{self.out.name}_turn_{turn:02d}",images,payload)
        value=parse_json(response["raw_response"])
        if set(value)!={"observation_id","skill","args","arrival_claim","reason"} or value["observation_id"]!=key.observation_id or value["arrival_claim"] is not False:
            raise ValueError("invalid_proposal_schema_or_identity")
        skill,args=value["skill"],value["args"]
        if skill=="translate":valid=set(args)=={"signed_distance_m","speed_mode"} and type(args["signed_distance_m"]) in (int,float) and args["signed_distance_m"] in (-.01,.01) and args["speed_mode"]=="slow"
        elif skill=="rotate":valid=set(args)=={"signed_angle_deg","speed_mode"} and type(args["signed_angle_deg"]) in (int,float) and args["signed_angle_deg"] in (-3,3) and args["speed_mode"]=="slow"
        else:valid=skill in {"observe","stop"} and args=={}
        if not valid:raise ValueError("unsupported_proposal_arguments")
        return value,{"source_key":asdict(key),"context":ctx,"prompt":payload,"response":response,"parsed":value}

    def assess(self,value,source_key,source_frame,now_s):
        skill=value["skill"];args=value["args"]
        v=math.copysign(.03,args["signed_distance_m"]) if skill=="translate" else 0.
        w=math.copysign(.1,args["signed_angle_deg"]) if skill=="rotate" else 0.
        state=self.monitor.snapshot(now_s)
        geometry=self.guard.assess(self.pose,v,w,.2,
            lambda vertices,horizon:self.cover.prove(vertices,now_s,horizon_s=horizon,anchor_id=self.anchor,static_scene=True,
                query_origin_xy=self.pose[:2],query_position_budget_m=.01,query_yaw_budget_rad=.01),
            support_valid=True,tracking_valid=state["consistent"],
            occupied_points=np.concatenate([p for _,p in self.occupied_history]))
        self.observation_id+=1
        current=ObservationKey(source_key.episode_id,source_key.goal_id,source_key.goal_epoch,self.observation_id,len(self.frames))
        displacement=float(np.linalg.norm(self.pose[:2]-np.array(source_frame["pose"])[:2]))
        yaw=float(abs(self.pose[2]-source_frame["pose"][2]))
        allowed,reason=admit_proposal(value,source_key,current,source_time_s=source_frame["observed_s"],now_s=now_s,
            pose_delta_m=displacement,yaw_delta_rad=yaw,stopped=True,pose_consistent=state["consistent"],
            target_valid=self.frame["target"]["valid"],geometry_supported=geometry["geometry_supported"])
        return {"admitted":allowed,"reason":reason,"new_key":asdict(current),"source_key":asdict(source_key),
            "source_frame_id":source_frame["frame_id"],"commit_frame_id":self.frame["frame_id"],
            "target":self.frame["target"],"pose_consistency":state,"geometry":geometry,"v":v,"w":w,
            "stationary_displacement_m":displacement,"stationary_yaw_rad":yaw,"general_motor_permission":False}
