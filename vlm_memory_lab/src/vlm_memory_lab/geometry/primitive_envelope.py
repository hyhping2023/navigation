"""One conservative complete envelope for pure translation or pure rotation.

The envelope contains the original sampled body/brake volumes, including their
sampling padding. Four centimetres of physical margin and pose/depth budgets
are preserved. Combined twists keep the existing sampled implementation.
"""
import math
import numpy as np

from .free_volume import box_vertices,local_from_base
from .swept_body import SweptBodyGuard
from .v17_pixel_volume import transform


class PrimitiveEnvelopeGuard(SweptBodyGuard):
    def envelopes(self,pose,v,w,duration_s):
        if v and w:raise ValueError("combined_twist_requires_sampled_fallback")
        pose=np.asarray(pose,float)
        horizon=duration_s+self.reaction+max(abs(v)/self.deceleration,abs(w)/self.angular_deceleration)
        output=[]
        for name,low,high in self.boxes:
            lo=low-[self.margin,self.margin,0];hi=high+[self.margin,self.margin,0]
            if v:
                distance=v*duration_s+math.copysign(abs(v)*self.reaction+v*v/(2*self.deceleration),v)
                lo=lo.copy();hi=hi.copy();lo[0]+=min(0.,distance);hi[0]+=max(0.,distance)
                # The reference linear-ramp integration budget is <= |v|dt/4;
                # its largest interval inflation is <= |v|dt. Retain both.
                pad=1.25*abs(v)*self.sample+1e-10
            else:
                angle=w*duration_s+math.copysign(abs(w)*self.reaction+w*w/(2*self.angular_deceleration),w) if w else 0.
                a,b=sorted([0.,angle]);corners=box_vertices(lo,hi)[::2,:2]
                xy=[]
                for x,y in corners:
                    phi=math.atan2(y,x);angles=[a,b]
                    for base in [-phi,math.pi/2-phi]:
                        for k in range(math.floor((a-base)/math.pi)-1,math.ceil((b-base)/math.pi)+2):
                            t=base+k*math.pi
                            if a<=t<=b:angles.append(t)
                    for t in angles:xy.append([x*math.cos(t)-y*math.sin(t),x*math.sin(t)+y*math.cos(t)])
                xy=np.asarray(xy);lo=np.r_[xy.min(0),lo[2]];hi=np.r_[xy.max(0),hi[2]]
                # Reference sampling padding is a square in the rotating body
                # axes. Its projection onto the initial axes can grow by sqrt2.
                pad=math.sqrt(2)*self.radius*abs(w)*self.sample+1e-10
            lo=lo-[pad,pad,0];hi=hi+[pad,pad,0]
            output.append({"body":name,"low_base_m":lo,"high_base_m":hi,
                "vertices_local_m":transform(box_vertices(lo,hi),local_from_base(pose)),
                "preserved_reference_sampling_padding_m":pad})
        return output,horizon

    def assess(self,pose,v,w,duration_s,volume_proof,*,support_valid,tracking_valid,occupied_points=None,audit_trace=None):
        if v and w:
            return super().assess(pose,v,w,duration_s,volume_proof,support_valid=support_valid,
                tracking_valid=tracking_valid,occupied_points=occupied_points,audit_trace=audit_trace)
        pose=np.asarray(pose,float)
        if (pose.shape!=(3,) or not np.isfinite(pose).all() or not all(math.isfinite(x) for x in [v,w,duration_s]) or
            abs(v)>.03+1e-12 or abs(w)>.1+1e-12 or not 0<duration_s<=2):raise ValueError("invalid_nearfield_motion")
        points=np.empty((0,3)) if occupied_points is None else np.asarray(occupied_points,float)
        if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError("invalid_occupied_evidence")
        result={"geometry_supported":False,"motion_authorized":False,"budget_calibrated":False,
            "signed_speed_m_s":float(v),"yaw_speed_rad_s":float(w),"duration_s":duration_s,
            "reaction_s":self.reaction,"braking_distance_m":abs(v)*self.reaction+v*v/(2*self.deceleration),
            "braking_angle_rad":abs(w)*self.reaction+w*w/(2*self.angular_deceleration),
            "checked_poses":0,"checked_volumes":0,"ground_contact_band_excluded_m":[0.,.02],
            "assessment":"complete_pure_primitive_envelope"}
        if not tracking_valid:return dict(result,reason="tracking_invalid")
        if not support_valid:return dict(result,reason="ground_support_unproven")
        env,horizon=self.envelopes(pose,v,w,duration_s);result["required_evidence_horizon_s"]=horizon
        result["checked_poses"]=1
        local_points=transform(points,np.linalg.inv(local_from_base(pose))) if len(points) else points
        for box in env:
            result["checked_volumes"]+=1
            lo,hi=box["low_base_m"],box["high_base_m"]
            if audit_trace is not None:audit_trace.append({"body":box["body"],"vertices_m":box["vertices_local_m"].tolist()})
            if len(points):
                # Keep the same occupied-cell/pose veto expansion as reference.
                veto_xy=.04*math.sqrt(2) if w else .04
                padding=np.array([veto_xy,veto_xy,.02])
                if ((local_points>=lo-padding)&(local_points<=hi+padding)).all(1).any():
                    return dict(result,reason="occupied_body_sweep",failed_body=box["body"],sweep_kind="complete_pure_primitive_envelope")
            proof=volume_proof(box["vertices_local_m"],horizon)
            if not proof["geometry_supported"]:
                return dict(result,reason=proof["reason"],failed_body=box["body"],sweep_kind="complete_pure_primitive_envelope",volume_proof=proof)
        return dict(result,geometry_supported=True,reason="pure_primitive_and_all_prefix_brakes_supported")
