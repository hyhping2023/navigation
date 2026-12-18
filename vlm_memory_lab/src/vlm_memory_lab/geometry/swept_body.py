"""Signed constant-twist body sweeps with a stop from every command prefix.

Sampling is enclosed by an XY Minkowski bound, not treated as continuous by
assertion. Known body collision bounds are calibration, not environment GT.
The nominal support plane excludes the ground-contact band below 20 mm;
continuous ground support is a separate prerequisite.
"""
import math
import numpy as np

from .free_volume import box_vertices, local_from_base
from .v17_pixel_volume import transform


def advance(pose, v, w, t):
    x, y, a = pose
    if abs(w) < 1e-12:
        return np.array([x+v*t*math.cos(a), y+v*t*math.sin(a), a+w*t])
    return np.array([x+v/w*(math.sin(a+w*t)-math.sin(a)),
                     y-v/w*(math.cos(a+w*t)-math.cos(a)), a+w*t])


class SweptBodyGuard:
    def __init__(self, collision_boxes, *, margin_m=.04, reaction_s=.1, linear_deceleration=.15,
                 angular_deceleration=.5, sample_s=1/30):
        values = [margin_m, reaction_s, linear_deceleration, angular_deceleration, sample_s]
        if not all(math.isfinite(x) and x > 0 for x in values) or margin_m < .04 or sample_s > 1/30:
            raise ValueError("invalid_guard_configuration")
        self.boxes = []
        for box in collision_boxes:
            lo, hi = np.asarray(box["bounds_base_m"], float)
            if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or not (hi > lo).all():
                raise ValueError("invalid_body_bounds")
            lo, hi = lo.copy(), hi.copy()
            lo[2] = max(lo[2], .02)
            if hi[2] > lo[2]:self.boxes.append((box["prim"], lo, hi))
        if not self.boxes:raise ValueError("missing_body_boxes")
        self.margin, self.reaction, self.deceleration, self.angular_deceleration, self.sample = values
        self.radius = max(float(np.linalg.norm(np.maximum(abs(lo[:2]), abs(hi[:2]))+margin_m)) for _, lo, hi in self.boxes)

    def assess(self, pose, v, w, duration_s, volume_proof, *, support_valid, tracking_valid,
               occupied_points=None, audit_trace=None):
        pose = np.asarray(pose, float)
        if (pose.shape != (3,) or not np.isfinite(pose).all() or
            not all(math.isfinite(x) for x in [v,w,duration_s]) or
            abs(v) > .03+1e-12 or abs(w) > .1+1e-12 or not 0 < duration_s <= 2):
            raise ValueError("invalid_nearfield_motion")
        points = np.empty((0, 3)) if occupied_points is None else np.asarray(occupied_points, float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("invalid_occupied_evidence")
        base = dict(geometry_supported=False, motion_authorized=False, budget_calibrated=False,
            signed_speed_m_s=float(v), yaw_speed_rad_s=float(w), duration_s=duration_s,
            reaction_s=self.reaction, braking_distance_m=abs(v)*self.reaction+v*v/(2*self.deceleration),
            braking_angle_rad=abs(w)*self.reaction+w*w/(2*self.angular_deceleration),
            checked_poses=0, checked_volumes=0, ground_contact_band_excluded_m=[0.,.02])
        if not tracking_valid:return dict(base, reason="tracking_invalid")
        if not support_valid:return dict(base, reason="ground_support_unproven")
        count = max(1, math.ceil(duration_s/self.sample))
        dt = duration_s/count
        # A nearest endpoint is at most dt/2 away; speed bounds apply to every
        # point, including offset upper-body corners and every brake interval.
        command_extra = (abs(v)+self.radius*abs(w))*dt/2
        required_horizon = duration_s+self.reaction+max(abs(v)/self.deceleration,abs(w)/self.angular_deceleration)
        base["required_evidence_horizon_s"] = required_horizon

        def check(q, extra, kind, prefix_s, brake_elapsed_s=None):
            base["checked_poses"] += 1
            if audit_trace is not None:
                audit_trace.append(dict(pose=q.tolist(),extra_xy_m=float(extra),kind=kind,
                    prefix_s=prefix_s,brake_elapsed_s=brake_elapsed_s))
            for name, lo, hi in self.boxes:
                pad = self.margin+extra
                vertices = transform(box_vertices(lo-[pad,pad,0.],hi+[pad,pad,0.]),local_from_base(q))
                base["checked_volumes"] += 1
                if len(points):
                    local_points = transform(points,np.linalg.inv(local_from_base(q)))
                    # Include 2 cm occupied-cell extent and provisional 2 cm
                    # pose budget in the veto; old occupied evidence is not free.
                    occupied_pad = np.array([pad+.04,pad+.04,.02])
                    if ((local_points >= lo-occupied_pad)&(local_points <= hi+occupied_pad)).all(1).any():
                        return dict(base, reason="occupied_body_sweep", failed_body=name, sweep_kind=kind, prefix_s=prefix_s)
                proof = volume_proof(vertices, required_horizon)
                if not proof["geometry_supported"]:
                    return dict(base, reason=proof["reason"], failed_body=name, sweep_kind=kind,
                                prefix_s=prefix_s, failed_pose=q.tolist(), volume_proof=proof)
            return None

        for t in np.linspace(0.,duration_s,count+1):
            prefix = advance(pose,v,w,float(t))
            failed = check(prefix,command_extra,"command",float(t))
            if failed:return failed
            # Reaction at the current twist, followed by bounded monotone
            # deceleration. Integrate each interval's average twist.
            q = prefix.copy()
            braking_duration = self.reaction+max(abs(v)/self.deceleration,abs(w)/self.angular_deceleration)
            edges = np.unique(np.r_[np.linspace(0,self.reaction,max(1,math.ceil(self.reaction/self.sample))+1),
                self.reaction+np.linspace(0,braking_duration-self.reaction,
                    max(1,math.ceil((braking_duration-self.reaction)/self.sample))+1),
                self.reaction+abs(v)/self.deceleration,
                self.reaction+abs(w)/self.angular_deceleration])
            integration_budget = 0.
            def velocity(s):
                return (math.copysign(max(0,abs(v)-self.deceleration*max(0,s-self.reaction)),v),
                        math.copysign(max(0,abs(w)-self.angular_deceleration*max(0,s-self.reaction)),w))
            for a,b in zip(edges[:-1],edges[1:]):
                va,wa = velocity(float(a)); vb,wb = velocity(float(b))
                # Simultaneous ramp curvature differs from a constant average
                # twist. A per-interval endpoint enclosure is valid regardless:
                # every intervening point lies within speed*dt of the first.
                extra=integration_budget+(abs(va)+self.radius*abs(wa))*(b-a)
                failed=check(q,extra,"brake",float(t),float(a))
                if failed:return failed
                q=advance(q,(va+vb)/2,(wa+wb)/2,float(b-a))
                # Piecewise-linear v,w have exact trapezoidal angle. Bound the
                # position error from replacing each ramp by its average twist.
                h=float(b-a)
                integration_budget += abs(va-vb)*h/4 + max(abs(va),abs(vb))*abs(wa-wb)*h*h/8
            failed=check(q,integration_budget,"brake_endpoint",float(t),float(braking_duration))
            if failed:return failed
        return dict(base, geometry_supported=True, reason="signed_body_and_prefix_brakes_supported")
