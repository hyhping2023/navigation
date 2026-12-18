"""Align at a measured outward waypoint before closing the final normal gap."""
import math
import numpy as np
from rgbdnav.planning import wrap,advance


class PrecisionEntry:
    def __init__(self,settings,arrival_region=None):
        self.settings=settings;self.commit=None;self.phase='move';self.last={}
        self.arrival_region=arrival_region or {}

    def waypoint(self,goal):
        q=np.asarray(goal,float).copy()
        q[:2]-=self.settings['outward_offset_m']*np.array([math.cos(q[2]),math.sin(q[2])])
        return q

    def remaining(self,pose,goal,arrival_offset_m=0.,longitudinal_tolerance_m=None):
        """Forward-only turn/line/turn/line suffix, checked on the live map."""
        p=self.settings;entry=self.waypoint(goal);steps=[]
        if self.phase=='move':
            distance=float(np.linalg.norm(entry[:2]-pose[:2]))
            bearing=math.atan2(entry[1]-pose[1],entry[0]-pose[0])
            angle=wrap(bearing-pose[2])
            steps.extend([(np.array([0.,math.copysign(.2,angle)]),abs(angle)/.2),
                          (np.array([.03,0.]),distance/.03)])
            angle=wrap(goal[2]-bearing)
        else:angle=wrap(goal[2]-pose[2])
        steps.append((np.array([0.,math.copysign(.2,angle)]),abs(angle)/.2))
        f=np.array([math.cos(goal[2]),math.sin(goal[2])])
        distance=p['outward_offset_m'] if self.phase=='move' else float((goal[:2]-pose[:2])@f)
        minimum=-.001 if longitudinal_tolerance_m is None else -longitudinal_tolerance_m
        if distance<minimum:return None
        steps.append((np.array([.03,0.]),max(0.,distance-arrival_offset_m)/.03))
        return [(vw,t) for vw,t in steps if t>1e-8]

    def command(self,p,frame,pose,goal,stopped):
        reference=p.staged_approach.precision_reference
        if not reference.active:
            self.last=dict(status='qualified_reference_required',motion_authority=False)
            return np.zeros(2)
        if self.commit!=reference.commits:
            self.commit=reference.commits;self.phase='move'
            self.checkpoint_identity_requested=False
        entry=self.waypoint(goal);f=np.array([math.cos(goal[2]),math.sin(goal[2])]);left=np.array([-f[1],f[0]])
        delta=goal[:2]-pose[:2];along=float(delta@f);lateral=float(delta@left)
        heading=wrap(goal[2]-pose[2]);s=self.settings
        # A small already-centred offset needs no outward move or reverse.
        if self.phase=='move' and abs(lateral)<=s['position_tolerance_m'] and abs(heading)<=s['yaw_tolerance_rad']:
            self.phase='ready'
        if self.phase=='ready':
            if abs(lateral)>p.close['lateral_tolerance_m'] or abs(heading)>s['maximum_final_heading_error_rad']:
                self.phase='move'
            else:
                self.last=dict(status='normal_approach_ready',phase=self.phase,entry_se2=entry.tolist(),
                    lateral_m=lateral,along_m=along,heading_error_rad=heading,motion_authority=False)
                return None
        if self.phase=='move' and np.linalg.norm(entry[:2]-pose[:2])<=s['position_tolerance_m']:
            if not stopped:p.status='depth_v2_precision_entry_brake';return np.zeros(2)
            self.phase='align'
        # Recheck the entire geometric suffix at its completion time. This is
        # a map feasibility test; only the actual native lease permits motion.
        region=self.arrival_region.get('enabled',False)
        offset=(self.arrival_region['longitudinal_fraction']*p.close['longitudinal_tolerance_m'] if region else 0.)
        steps=self.remaining(pose,goal,offset,p.close['longitudinal_tolerance_m'] if region else None)
        q=np.asarray(pose).copy()
        total=0. if steps is None else sum(t for _,t in steps)
        valid=steps is not None
        for vw,t in steps or []:
            if not p.checker.motion(q,vw,t,evaluation_time_s=frame.time_s+total):
                valid=False;break
            q=advance(q,vw,t)
        endpoint_native_valid=False
        if region and valid:
            final_delta=goal[:2]-q[:2]
            valid=(abs(final_delta@f)<=p.close['longitudinal_tolerance_m'] and
                abs(final_delta@left)<=p.close['lateral_tolerance_m'] and
                abs(wrap(goal[2]-q[2]))<=p.close['yaw_tolerance_rad'])
            if valid:
                endpoint_native_valid=bool(p.checker.certify_native_lease(q,np.zeros(2),np.zeros(2)))
                valid=endpoint_native_valid
        self.last=dict(status='entry_suffix_checked',phase=self.phase,entry_se2=entry.tolist(),
            lateral_m=lateral,along_m=along,heading_error_rad=heading,geometry_suffix_valid=bool(valid),
            geometry_suffix_seconds=total,map_revision=p.grid.revision,motion_authority=False,
            reference_commit=reference.commits)
        if region:
            self.last.update(arrival_region_offset_m=offset,
                original_longitudinal_tolerance_m=p.close['longitudinal_tolerance_m'],
                original_lateral_tolerance_m=p.close['lateral_tolerance_m'],
                planned_arrival_region_se2=q.tolist() if valid else None,
                arrival_region_endpoint_native_valid=endpoint_native_valid)
        p.action_audit=dict(p.goal_assessment,planning_goal_role='measured_precision_entry',
            planning_goal_se2=entry.tolist(),route_certified=False,planning_goal_route_certified=False,
            precision_entry_suffix_geometry_valid=bool(valid),map_revision=p.grid.revision)
        p.arrival_frames=[]
        if not valid:
            p.status='depth_v2_precision_entry_suffix_not_clear';return np.zeros(2)
        if self.phase=='align':
            if abs(heading)<=s['yaw_tolerance_rad']:
                p.status='depth_v2_precision_entry_aligned_hold'
                if stopped:self.phase='ready'
                return np.zeros(2)
            error=heading;speed=0.;p.status='depth_v2_precision_entry_turn_normal'
        else:
            distance=float(np.linalg.norm(entry[:2]-pose[:2]))
            error=wrap(math.atan2(entry[1]-pose[1],entry[0]-pose[0])-pose[2])
            speed=min(.03,distance*.7) if abs(error)<=s['travel_heading_error_rad'] else 0.
            p.status='depth_v2_precision_entry_translate' if speed else 'depth_v2_precision_entry_turn_to_waypoint'
        command=np.array([speed,np.clip(error*1.5,-.2,.2)])
        if abs(error)<.015:command[1]=0.
        if not command.any() or not p._gate(pose,command):
            p.status='depth_v2_precision_entry_current_motion_not_clear';return np.zeros(2)
        return command
