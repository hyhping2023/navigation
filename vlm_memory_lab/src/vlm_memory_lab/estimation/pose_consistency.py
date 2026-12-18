"""Reject observed cumulative pose disagreement that exceeds an allocated budget.

This is a consistency lower bound, not a calibrated upper confidence bound.
Depth poses use measured, rank-qualified geometry but may share an odometry
initialization; agreement cannot establish independent correctness or slip-free
motion. Positive states alone never validate future errors or authorize motors.
"""
import math


class PoseConsistencyMonitor:
    def __init__(self,anchor_id,*,allocated_position_m=.01,allocated_yaw_rad=.01,
                 position_reserve_m=.002,yaw_reserve_rad=.002,maximum_observation_gap_s=.15,
                 on_fault=None):
        vals=[allocated_position_m,allocated_yaw_rad,position_reserve_m,yaw_reserve_rad,maximum_observation_gap_s]
        if not anchor_id or not all(math.isfinite(v) and v>0 for v in vals) or position_reserve_m>=allocated_position_m or yaw_reserve_rad>=allocated_yaw_rad:
            raise ValueError("invalid_pose_consistency_contract")
        self.anchor_id=anchor_id
        self.allocated_position_m,self.allocated_yaw_rad,self.position_reserve,self.yaw_reserve,self.maximum_gap=vals
        self.on_fault=on_fault
        self.last_time_s=None;self.last_frame_id=-1;self.last_depth_qualified=False
        self.position_lower_bound_m=self.position_reserve;self.yaw_lower_bound_rad=self.yaw_reserve
        self.latched_reason=None;self.fault_time_s=None

    def _fault(self,reason,time_s):
        if self.latched_reason is None:
            self.latched_reason=reason;self.fault_time_s=time_s
            if self.on_fault is not None:self.on_fault()

    def update(self,sensor_pose,depth_pose,time_s,frame_id,*,anchor_id,depth_geometry_qualified,anchor_only=False):
        if (not math.isfinite(time_s) or time_s<0 or not isinstance(frame_id,int) or frame_id<0 or
            len(sensor_pose)!=3 or len(depth_pose)!=3 or not all(math.isfinite(v) for v in [*sensor_pose,*depth_pose])):
            self._fault("invalid_pose_measurement",time_s)
            raise ValueError("invalid_pose_measurement")
        if self.last_time_s is not None and (time_s<=self.last_time_s or frame_id<=self.last_frame_id):
            self._fault("duplicate_or_noncausal_pose_measurement",time_s)
            raise ValueError("duplicate_or_noncausal_pose_measurement")
        if anchor_id!=self.anchor_id:self._fault("pose_anchor_changed",time_s)
        if self.last_time_s is not None and time_s-self.last_time_s>self.maximum_gap+1e-8:self._fault("pose_observation_gap",time_s)
        if anchor_only:
            if self.last_time_s is not None or any(abs(v)>1e-9 for v in [*sensor_pose,*depth_pose]):self._fault("invalid_pose_anchor",time_s)
        elif not depth_geometry_qualified:self._fault("depth_geometry_unqualified",time_s)
        else:
            position=math.hypot(sensor_pose[0]-depth_pose[0],sensor_pose[1]-depth_pose[1])
            yaw=abs(math.atan2(math.sin(sensor_pose[2]-depth_pose[2]),math.cos(sensor_pose[2]-depth_pose[2])))
            self.position_lower_bound_m=max(self.position_lower_bound_m,self.position_reserve+position)
            self.yaw_lower_bound_rad=max(self.yaw_lower_bound_rad,self.yaw_reserve+yaw)
            if self.position_lower_bound_m>self.allocated_position_m:self._fault("cumulative_position_disagreement",time_s)
            if self.yaw_lower_bound_rad>self.allocated_yaw_rad:self._fault("cumulative_yaw_disagreement",time_s)
        self.last_time_s=time_s;self.last_frame_id=frame_id
        self.last_depth_qualified=bool(depth_geometry_qualified and not anchor_only)
        return self.snapshot(time_s)

    def snapshot(self,now_s):
        if not math.isfinite(now_s) or now_s<0 or (self.last_time_s is not None and now_s<self.last_time_s-1e-8):
            raise ValueError("invalid_pose_budget_query_time")
        stale=self.last_time_s is None or now_s-self.last_time_s>self.maximum_gap+1e-8
        if stale and self.last_time_s is not None:self._fault("pose_observation_gap",now_s)
        consistent=self.latched_reason is None and not stale and self.last_depth_qualified
        return {"consistent":consistent,"reason":self.latched_reason or ("awaiting_qualified_depth" if not consistent else "observed_consistency_within_allocation"),
            "anchor_id":self.anchor_id,"last_observed_s":self.last_time_s,"frame_id":self.last_frame_id,
            "position_disagreement_lower_bound_m":self.position_lower_bound_m,"yaw_disagreement_lower_bound_rad":self.yaw_lower_bound_rad,
            "allocated_position_m":self.allocated_position_m,"allocated_yaw_rad":self.allocated_yaw_rad,
            "latched_fault":self.latched_reason is not None,"fault_time_s":self.fault_time_s,
            "bound_calibrated":False,"future_error_bound_validated":False,"motion_authorized":False}


class PoseBudgetGatedCover:
    """Apply current observed consistency before using any stored geometry.

    The allocated geometry budgets are preserved; a small disagreement never
    shrinks margins. A latched pose fault invalidates the underlying archive.
    """
    def __init__(self,cover,monitor):self.cover,self.monitor=cover,monitor

    def prove(self,vertices,now_s,**kwargs):
        state=self.monitor.snapshot(now_s)
        if state["latched_fault"]:self.cover.depth.invalidate()
        if not state["consistent"]:
            return {"geometry_supported":False,"reason":"pose_budget_"+state["reason"],"pose_consistency":state,"motion_authorized":False}
        position=kwargs.get("query_position_budget_m",.01);yaw=kwargs.get("query_yaw_budget_rad",.01)
        if (position<state["position_disagreement_lower_bound_m"] or yaw<state["yaw_disagreement_lower_bound_rad"]):
            return {"geometry_supported":False,"reason":"query_pose_budget_below_observed_disagreement","pose_consistency":state,"motion_authorized":False}
        if position<state["allocated_position_m"] or yaw<state["allocated_yaw_rad"]:
            return {"geometry_supported":False,"reason":"query_pose_budget_below_allocation","pose_consistency":state,"motion_authorized":False}
        result=self.cover.prove(vertices,now_s,**kwargs)
        return dict(result,pose_consistency=state,motion_authorized=False)
