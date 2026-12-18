"""Separate finite setup evidence from measured depth in a complete partition.

An initial clearance prior is an explicit experimental assumption, fixed in the
first local frame. It is never moved, renewed by a trajectory, or written into
the measured depth archive. All results remain nominal and deny motor authority.
"""
from dataclasses import dataclass
import math
import numpy as np

from .free_volume import box_vertices


@dataclass(frozen=True)
class FixedInitialClearance:
    anchor_id: str
    source_id: str
    observed_s: float
    valid_until_s: float
    center_xy: tuple
    radius_m: float
    z_range_m: tuple
    position_budget_m: float
    front_limit_x_m: float | None = None
    front_crop_exempt_below_z_m: float | None = None

    def __post_init__(self):
        values=[self.observed_s,self.valid_until_s,*self.center_xy,self.radius_m,*self.z_range_m,self.position_budget_m]
        if (len(self.center_xy)!=2 or len(self.z_range_m)!=2 or not all(math.isfinite(x) for x in values) or
            not 0 <= self.observed_s < self.valid_until_s or not 0 < self.radius_m <= .5 or
            self.z_range_m[0] < .02 or self.z_range_m[1] > 1.15 or self.z_range_m[0] >= self.z_range_m[1] or
            self.position_budget_m < 0 or not self.source_id or not self.anchor_id or
            (self.front_limit_x_m is not None and not math.isfinite(self.front_limit_x_m)) or
            (self.front_crop_exempt_below_z_m is not None and
                (not math.isfinite(self.front_crop_exempt_below_z_m) or
                 not self.z_range_m[0]<self.front_crop_exempt_below_z_m<self.z_range_m[1]))):
            raise ValueError("invalid_initial_clearance_contract")
        # Frozen arrays/tuples are required so callers cannot move the prior
        # through an externally mutated list even though the dataclass is frozen.
        object.__setattr__(self,"center_xy",tuple(self.center_xy))
        object.__setattr__(self,"z_range_m",tuple(self.z_range_m))

    def contains(self,vertices,now_s,horizon_s,*,anchor_id,static_scene,query_origin_xy,
                 query_position_budget_m,query_yaw_budget_rad):
        if anchor_id != self.anchor_id or not static_scene:return False
        if not self.observed_s <= now_s or now_s+horizon_s > self.valid_until_s:return False
        radius=float(np.max(np.linalg.norm(vertices[:,:2]-query_origin_xy,axis=1)))
        padding=self.position_budget_m+query_position_budget_m+radius*query_yaw_budget_rad
        expanded=box_vertices(vertices.min(0)-[padding,padding,0],vertices.max(0)+[padding,padding,0])
        if (expanded[:,2].min() < self.z_range_m[0]-1e-12 or expanded[:,2].max() > self.z_range_m[1]+1e-12 or
            np.max(np.linalg.norm(expanded[:,:2]-self.center_xy,axis=1)) > self.radius_m-1e-12):return False
        return (self.front_limit_x_m is None or expanded[:,0].max() <= self.front_limit_x_m-1e-12 or
            (self.front_crop_exempt_below_z_m is not None and expanded[:,2].max()<=self.front_crop_exempt_below_z_m))


class InitialDepthCover:
    def __init__(self,depth_memory,prior=None,*,minimum_xy_m=.005,maximum_depth=16,maximum_nodes=1023):
        if not math.isfinite(minimum_xy_m) or minimum_xy_m<=0 or not 1<=maximum_depth<=20 or not 1<=maximum_nodes<=8191:
            raise ValueError("invalid_partition_limits")
        if prior is not None and prior.anchor_id != depth_memory.anchor_id:raise ValueError("initial_prior_anchor_mismatch")
        self.depth=depth_memory
        self.prior=prior
        self.minimum=minimum_xy_m
        self.maximum_depth=maximum_depth
        self.maximum_nodes=maximum_nodes
        self.prior_revoked=False
        self.revocation=None
        self.trajectory=[]

    def record_pose(self,pose,time_s,frame_id):
        pose=np.asarray(pose,float)
        if pose.shape!=(3,) or not np.isfinite(pose).all() or not math.isfinite(time_s) or time_s<0:
            raise ValueError("invalid_entry_pose")
        if self.trajectory and (time_s<=self.trajectory[-1]["time_s"] or frame_id<=self.trajectory[-1]["frame_id"]):
            raise ValueError("noncausal_entry_pose")
        if len(self.trajectory)>=2048:
            self.depth.invalidate()
            raise ValueError("entry_trajectory_capacity_requires_stop")
        self.trajectory.append({"pose":pose.tolist(),"time_s":time_s,"frame_id":int(frame_id)})
        # Recording a path deliberately creates no free-space witness.

    def veto_initial_prior(self,occupied_points_local,time_s,frame_id):
        points=np.asarray(occupied_points_local,float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError("invalid_occupied_points")
        if not math.isfinite(time_s) or time_s<0 or not isinstance(frame_id,(int,np.integer)) or frame_id<0:
            raise ValueError("invalid_occupied_source")
        if self.prior is None or self.prior_revoked or not len(points):return
        p=self.prior
        selected=(points[:,2]>=p.z_range_m[0])&(points[:,2]<=p.z_range_m[1])
        selected&=np.linalg.norm(points[:,:2]-p.center_xy,axis=1)<=p.radius_m+p.position_budget_m+.02
        if p.front_limit_x_m is not None:
            inside_front=points[:,0]<=p.front_limit_x_m+p.position_budget_m+.02
            if p.front_crop_exempt_below_z_m is not None:inside_front|=points[:,2]<=p.front_crop_exempt_below_z_m+.02
            selected&=inside_front
        if selected.any():
            self.prior_revoked=True
            self.revocation={"reason":"occupied_observation_contradicts_setup_prior","time_s":time_s,
                "frame_id":frame_id,"point_local_m":points[selected][0].tolist()}

    def prove(self,vertices,now_s,*,horizon_s,anchor_id,static_scene,query_origin_xy,
              query_position_budget_m=.01,query_yaw_budget_rad=.01):
        vertices=np.asarray(vertices,float);origin=np.asarray(query_origin_xy,float)
        if (vertices.shape!=(8,3) or not np.isfinite(vertices).all() or origin.shape!=(2,) or not np.isfinite(origin).all() or
            not all(math.isfinite(x) and x>=0 for x in [now_s,horizon_s,query_position_budget_m,query_yaw_budget_rad])):
            raise ValueError("invalid_cover_query")
        base={"geometry_supported":False,"motion_authorized":False,"budget_calibrated":False,
            "prior_written_to_depth_map":False,"trajectory_generates_free_evidence":False,
            "partition_nodes":0,"prior_leaves":0,"depth_leaves":0,"depth_sources":[],"leaves":[]}
        if anchor_id!=self.depth.anchor_id or not self.depth.tracking_valid:return dict(base,reason="untrusted_local_frame")
        if now_s<self.depth.last_time_s-1e-8:return dict(base,reason="query_precedes_latest_observation")
        depth_sources={}
        def visit(v,level):
            base["partition_nodes"]+=1
            if base["partition_nodes"]>self.maximum_nodes:return False,"partition_budget_exhausted",v
            if self.prior is not None and not self.prior_revoked and self.prior.contains(v,now_s,horizon_s,
                anchor_id=anchor_id,static_scene=static_scene,query_origin_xy=origin,
                query_position_budget_m=query_position_budget_m,query_yaw_budget_rad=query_yaw_budget_rad):
                base["prior_leaves"]+=1
                base["leaves"].append({"kind":"privileged_fixed_setup_prior","source_id":self.prior.source_id,
                    "observed_s":self.prior.observed_s,"valid_until_s":self.prior.valid_until_s,
                    "low_m":v.min(0).tolist(),"high_m":v.max(0).tolist()})
                return True,None,None
            proof=self.depth.prove(v,now_s,horizon_s=horizon_s,anchor_id=anchor_id,static_scene=static_scene,
                query_origin_xy=origin,query_position_budget_m=query_position_budget_m,query_yaw_budget_rad=query_yaw_budget_rad)
            if proof["geometry_supported"]:
                base["depth_leaves"]+=1
                depth_sources[proof["source_frame_id"]]={k:proof[k] for k in ["source_frame_id","observed_s","valid_until_s"]}
                base["leaves"].append({"kind":"measured_depth",**proof,"low_m":v.min(0).tolist(),"high_m":v.max(0).tolist()})
                return True,None,None
            low,high=v.min(0),v.max(0);span=high-low
            if (self.prior is not None and self.prior.front_crop_exempt_below_z_m is not None and
                low[2]<self.prior.front_crop_exempt_below_z_m<high[2] and level<self.maximum_depth):
                # Split at the explicit observation-availability height. Closed
                # children cover the interface, without calling a low blind
                # band newly measured free or ignoring its occupied returns.
                middle=self.prior.front_crop_exempt_below_z_m
                lo_high=high.copy();lo_high[2]=middle
                hi_low=low.copy();hi_low[2]=middle
                for child in [box_vertices(low,lo_high),box_vertices(hi_low,high)]:
                    passed,reason,missing=visit(child,level+1)
                    if not passed:return False,reason,missing
                return True,None,None
            # Split complete closed AABBs, whose union encloses the original
            # rotated prism. No success from just the vertices or volume ratio.
            axis=int(np.argmax(span[:2]))
            if level>=self.maximum_depth or span[axis]<=self.minimum:
                return False,proof["reason"],v
            middle=(low[axis]+high[axis])/2
            first_high=high.copy();first_high[axis]=middle
            second_low=low.copy();second_low[axis]=middle
            for child in [box_vertices(low,first_high),box_vertices(second_low,high)]:
                passed,reason,missing=visit(child,level+1)
                if not passed:return False,reason,missing
            return True,None,None
        passed,reason,missing=visit(vertices,0)
        base["depth_sources"]=list(depth_sources.values())
        base["geometry_supported"]=passed
        base["reason"]="complete_source_backed_initial_depth_partition" if passed else reason
        if missing is not None:base["first_unproved_volume_m"]={"low":missing.min(0).tolist(),"high":missing.max(0).tolist()}
        base["initial_prior_revoked"]=self.prior_revoked
        return base
