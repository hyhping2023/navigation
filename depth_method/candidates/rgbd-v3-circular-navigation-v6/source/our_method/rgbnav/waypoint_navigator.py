"""Rotation-clear observation stations connected by collision-checked curves."""
import math
import numpy as np
from .curvature_navigator import CurvatureNavigator
from .curvature_map import ArcChecker


def wrap(angle):return math.atan2(math.sin(angle),math.cos(angle))


class RotationPocket:
    """Full-turn swept disk, including complete cells and stopping error.

    The rectangle contains its rotation origin. Its union over all headings
    is the disk through its farthest padded corner, not an inscribed circle.
    Every intersecting cell must be known and free.
    """
    def __init__(self,grid):
        self.grid=grid;self.checker=ArcChecker(grid)
        a,b,c,d=grid.config['robot']['footprint_xy_m'];m=self.checker.margin
        self.radius=math.hypot(max(abs(a),abs(c))+m,max(abs(b),abs(d))+m)
        self.reserve=grid.config['waypoints']['stopping_reserve_m'];self.last_reason='unchecked'

    def clear(self,xy,*,reserve=True):
        g=self.grid;xy=np.asarray(xy);radius=self.radius+(self.reserve if reserve else 0.)
        lo,hi=g.cells(xy-radius),g.cells(xy+radius)
        if not (g.inside(lo) and g.inside(hi)):
            self.last_reason='rotation_disk_map_boundary';return False
        x,y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing='ij')
        cells=np.column_stack((x.ravel(),y.ravel()))
        delta=np.maximum(abs(g.xy(cells)-xy)-g.resolution*.5,0.)
        cells=cells[np.sum(delta**2,axis=1)<=radius**2+1e-12]
        indices=tuple(cells.T)
        if self.checker.occupied[indices].any():self.last_reason='obstacle_in_rotation_disk';return False
        if not self.checker.known[indices].all():self.last_reason='unknown_in_rotation_disk';return False
        self.last_reason='known_free_full_rotation_disk';return True


class TargetTurnSpace:
    """Reserve the actual turn toward the target, including padded corners."""
    def __init__(self,grid):
        self.grid=grid;self.last_reason='unchecked'

    def clear(self,pose,target_heading,*,reserve=True):
        checker=ArcChecker(self.grid)
        if reserve:checker.margin+=self.grid.config['waypoints']['stopping_reserve_m']
        error=wrap(target_heading-pose[2]);wiggle=self.grid.config['waypoints'].get('recheck_heading_reserve_rad',.2)
        lo,hi=min(0.,error-wiggle),max(0.,error+wiggle)
        if self.grid.config.get('hierarchical',{}).get('enabled'):
            poses=np.tile(np.asarray(pose,float),(max(2,int(math.ceil((hi-lo)/.03))+1),1))
            poses[:,2]+=np.linspace(lo,hi,len(poses))
            ok=bool(checker.batch_poses(poses,require_known=True).all())
            self.last_reason='known_free_target_turn_sweep' if ok else 'blocked_or_unknown_target_turn_sweep'
            return ok
        for delta in np.linspace(lo,hi,max(2,int(math.ceil((hi-lo)/.03))+1)):
            cells=checker.cells_under_body(np.asarray(pose[:2]),pose[2]+delta,checker.margin)
            if cells is None:self.last_reason='turn_space_map_boundary';return False
            indices=tuple(cells.T)
            if checker.occupied[indices].any():self.last_reason='obstacle_in_target_turn_sweep';return False
            if not checker.known[indices].all():self.last_reason='unknown_in_target_turn_sweep';return False
        self.last_reason='known_free_target_turn_sweep';return True


class WaypointNavigator(CurvatureNavigator):
    def reset(self):
        super().reset();self.station_phase='initial_scan';self.station_id=0
        if self.config['waypoints']['stopping_reserve_m']<self.config['waypoints']['arrival_tolerance_m']:
            raise ValueError('Stopping reserve must cover waypoint arrival tolerance')
        self.station_started=0.;self.observe_started=0.;self.station_checks=[]
        self.last_station_check=-1e6;self.reacquire_index=0;self.reacquire_heading=None
        self.station_reserved=False;self.station_radius=None
        self.station_heading=None;self.visited_stations=[]

    def directed(self):return self.config['waypoints'].get('rotation_mode')=='target_sweep'

    def turn_clear(self,grid,pose,heading,*,reserve=True):
        if self.directed():return TargetTurnSpace(grid).clear(pose,heading,reserve=reserve)
        return RotationPocket(grid).clear(pose[:2],reserve=reserve)

    def station_detection_due(self,time_s):
        return self.station_phase=='observe' and time_s-self.last_station_check>=.3-1e-8

    def record_station_detection(self,time_s,detection_count,*,accepted=True):
        if time_s<=self.last_station_check:raise ValueError('Station detection timestamps must increase')
        self.last_station_check=float(time_s)
        self.station_checks.append((float(time_s),int(detection_count) if accepted else 0))

    def standing_goals(self,grid,pose,center,*,precision=False):
        candidates=super().standing_goals(grid,pose,center,precision=precision)
        return np.array([g for g in candidates if self.turn_clear(grid,g[:3],g[2])],float).reshape(-1,4)

    def approach_goals(self,grid,pose,target,time_s,center):
        return self.standing_goals(grid,pose,center)

    def approach_center(self,target,time_s,fine):
        return fine if fine is not None else target.center

    def final_position_ready(self,target,pose,time_s,distance):
        return distance is not None and min(self.p['target_standoff_candidates_m'])-.06<=distance<=self.p['preferred_standoff_m']+.1

    def arrival_ready(self,target,pose,time_s,distance,bearing):
        return self.final_position_ready(target,pose,time_s,distance) and abs(bearing)<.07

    def target_bearing(self,target,pose,time_s):
        return target.bearing_error(pose,time_s)

    def progress_failure(self,pose,time_s,target):
        if self.progress_anchor is None or np.linalg.norm(pose[:2]-self.progress_anchor[0])>.1:self.progress_anchor=(pose[:2].copy(),time_s)
        return time_s-self.progress_anchor[1]>self.config['lattice']['no_translation_timeout_s']

    def position_command(self,pose,remaining):
        delta=self.goal[:2]-pose[:2];error=wrap(math.atan2(delta[1],delta[0])-pose[2])
        command=np.array([min(.18,max(.04,1.4*(remaining-.04)))*max(0.,math.cos(error)),np.clip(2.5*error,-.7,.7)])
        if abs(error)>.5:command[0]=0.
        return command

    def no_station_result(self,grid,pose,target,time_s,info):
        return self.output([0.,0.],'no_reachable_rotation_clear_station',info)

    def revisit_allowed(self,xy,pose,target,time_s):
        return False

    def alignment_tolerance(self):return .055

    def alignment_error(self,target,pose,time_s,bearing):return bearing

    def observation_alignment_needed(self,target,pose,time_s,bearing):return abs(bearing)>.07

    def frontier_goals(self,grid,pose,time_s):
        # Stand farther inside the observed side of a frontier so the complete
        # full-turn disk fits, rather than only one heading of the rectangle.
        raw=super().frontier_goals(grid,pose,time_s);pocket=RotationPocket(grid);goals=[]
        for q in raw:
            delta=q[:2]-pose[:2];distance=np.linalg.norm(delta)
            for retreat in (0.,.2,.4):
                if distance-retreat<.25:continue
                xy=q[:2]-delta/distance*retreat
                if self.turn_clear(grid,[*xy,q[2]],q[2]):goals.append([*xy,q[2],0.]);break
        return np.array(goals,float).reshape(-1,4)

    def replan(self,grid,pose,target,time_s,*,docking=False):
        confirmed=target.confirmed(time_s);self.mode='approach' if confirmed else 'explore'
        fine=target.fine_center(time_s) if confirmed else None
        center=self.approach_center(target,time_s,fine)
        pocket=RotationPocket(grid)
        goals=self.approach_goals(grid,pose,target,time_s,center) if confirmed else self.frontier_goals(grid,pose,time_s)
        def not_repeated(xy):
            return self.revisit_allowed(xy,pose,target,time_s) or not any(time_s-t<30. and np.linalg.norm(np.asarray(xy)-point)<.20 for t,point in self.visited_stations)
        fine_range=np.linalg.norm(fine[:2]-pose[:2]) if fine is not None else float('inf')
        already_final=self.final_position_ready(target,pose,time_s,fine_range)
        if self.directed() and not already_final:
            goals=np.array([g for g in goals if not_repeated(g[:2])],float).reshape(-1,4)
        if confirmed and not len(goals):
            direction=math.atan2(center[1]-pose[1],center[0]-pose[0]);candidates=[]
            for distance in (.3,.6,.9,1.2):
                for offset in (0.,-.4,.4,-.8,.8):
                    xy=pose[:2]+distance*np.array([math.cos(direction+offset),math.sin(direction+offset)])
                    remaining=np.linalg.norm(center[:2]-xy)
                    if remaining<.6 or (self.directed() and not not_repeated(xy)) or not self.turn_clear(grid,[*xy,direction],direction):continue
                    candidates.append([*xy,direction,remaining*.3])
            goals=np.array(candidates,float).reshape(-1,4)
        path,complete,info,selected=self.planner.plan(grid,pose,goals)
        self.plan_id+=1;self.last_plan=time_s;self.plan_start=pose.copy();self.plan_info=info
        self.last_target_center=target.center.copy() if confirmed else None
        self.goal_center=center.copy() if confirmed else None
        self.goal=None;self.path_se2=np.empty((0,3));self.path=np.empty((0,2))
        self.plan_complete=False;self.goal_role='transit' if confirmed else 'search';self.dock_refined=False
        self.station_reserved=False;self.station_radius=pocket.radius+pocket.reserve
        if len(path):
            lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))]
            heading=lambda q:math.atan2(center[1]-q[1],center[0]-q[0]) if confirmed else float(q[2])
            candidates=[i for i in range(1,len(path)) if lengths[i]>=.2 and self.turn_clear(grid,path[i],heading(path[i]))
                and (not self.directed() or already_final or not_repeated(path[i,:2]))]
            within=[i for i in candidates if lengths[i]<=self.config['waypoints']['leg_length_m']]
            endpoint=np.array([*selected[:2],path[-1,2]]) if selected is not None else None
            if complete and selected is not None and lengths[-1]<self.config['waypoints']['leg_length_m']+.12 and self.turn_clear(grid,endpoint,heading(endpoint)) and (not self.directed() or already_final or not_repeated(selected[:2])):
                self.goal=selected.copy();self.path_se2=path;self.plan_complete=True
            elif candidates:
                index=within[-1] if within else candidates[0]
                self.path_se2=path[:index+1];self.goal=path[index].copy()
            if self.goal is not None:
                # Travel follows the route tangent. Object-facing rotation is
                # an explicit station phase, independent of parking XY error.
                self.goal[2]=self.path_se2[-1,2]
                self.station_heading=heading(self.goal)
                self.station_reserved=True;self.station_id+=1
        self.path=self.path_se2[:,:2];self.station_phase='travel'
        self.controller.reset();self.station_checks=[];self.arrival_stamps.clear()
        self.plan_info.update(station_rotation_reserved=self.station_reserved,
            station_rotation_radius_m=self.station_radius,station_id=self.station_id)

    def output(self,command,reason,info,*,failure=None,terminal=False):
        info.update(stage=self.station_phase,station_phase=self.station_phase,station_id=self.station_id,
            waypoint_pose=self.goal.tolist() if self.goal is not None else None,
            waypoint_rotation_reserved=self.station_reserved,waypoint_rotation_radius_m=self.station_radius,
            waypoint_rotation_mode=self.config['waypoints'].get('rotation_mode','full_circle'),
            waypoint_target_heading_rad=self.station_heading,
            station_detection_times_s=[t for t,n in self.station_checks],
            station_detection_counts=[n for t,n in self.station_checks],
            observation_cycle='travel_brake_face_center_fresh_detection_replan')
        return super().output(command,reason,info,failure=failure,terminal=terminal)

    def turn(self,checker,pose,error):
        command=np.array([0.,np.clip(2.5*error,-.7,.7)])
        return command if checker.controls(pose,command[None],.25) else np.zeros(2)

    def step(self,grid,geometry,target,time_s):
        self.time_s=time_s;T=geometry.map_from_base
        pose=np.array([*T[:2,3],math.atan2(T[1,0],T[0,0])]);checker=ArcChecker(grid)
        confirmed=target.confirmed(time_s);fine=target.fine_center(time_s) if confirmed else None
        distance=float(np.linalg.norm(fine[:2]-pose[:2])) if fine is not None else None
        bearing=self.target_bearing(target,pose,time_s) if confirmed else None
        info={'pose_xy':pose[:2].tolist(),'pose_yaw':pose[2],'target_confirmed':confirmed,
              'target_center_range_m':distance,'target_center_bearing_error_rad':bearing,
              'segmentation_source_age_s':float(time_s-target.last_seen),
              'effective_margin_m':checker.margin,'motion_constraints':'rotation_clear_waypoint_cycles'}
        target_heading=wrap(pose[2]+bearing) if confirmed else self.station_heading
        info['station_target_heading_rad']=target_heading
        if self.terminal:return self.output([0.,0.],'arrival_latched',info,terminal=True)
        if not geometry.tracked:
            if self.lost_since is None:self.lost_since=time_s
            return self.output([0.,0.],'visual_tracking_lost',info,
                failure='localization_lost' if time_s-self.lost_since>self.p['lost_timeout_s'] else None)
        self.lost_since=None
        if not self.scan_complete:
            if self.last_yaw is not None:self.scan_travel+=abs(wrap(pose[2]-self.last_yaw))
            self.last_yaw=pose[2];self.covered[int(((pose[2]+math.pi)%(2*math.pi))/(2*math.pi)*12)%12]=True
            if self.scan_start is None:self.scan_start=time_s
            early=False
            if confirmed and time_s-target.last_seen<.6 and time_s-self.last_plan>1.:
                # A single safe final orientation does not prove that the
                # arrival-to-target turn fits. End scanning only after a
                # reachable station and its actual turn have been reserved.
                if len(self.standing_goals(grid,pose,target.center,precision=True)):
                    self.replan(grid,pose,target,time_s)
                    early=bool(self.goal is not None and self.station_reserved)
                    if not early:self.station_phase='initial_scan'
            full=self.covered.sum()==12 or self.scan_travel>=2*math.pi-.12
            if early or full or time_s-self.scan_start>=self.p['initial_scan_timeout_s']:
                self.scan_complete=True;self.scan_exit_reason='confirmed_rotation_clear_station' if early else 'panorama_complete' if full else 'scan_budget'
                self.station_phase='travel'
                self.progress_anchor=(pose[:2].copy(),time_s)
            else:
                for sign in (self.scan_direction,-self.scan_direction):
                    command=np.array([0.,sign*.7])
                    if checker.controls(pose,command[None],.25) or checker.motion(pose,command,.35,observation=True):
                        self.scan_direction=sign;return self.output(command,'initial_panorama',info)
                if self.scan_blocked_since is None:self.scan_blocked_since=time_s
                if time_s-self.scan_blocked_since<1.:return self.output([0.,0.],'initial_scan_obstructed',info)
                self.scan_complete=True;self.scan_exit_reason='scan_obstructed';self.progress_anchor=(pose[:2].copy(),time_s)
        if self.progress_failure(pose,time_s,target):
            return self.output([0.,0.],'no_translation_progress',info,failure='navigation_stalled')
        if self.plan_start is None or (self.goal is None and time_s-self.last_plan>1.):self.replan(grid,pose,target,time_s)
        if confirmed and self.mode!='approach':self.replan(grid,pose,target,time_s)
        info['goal_pose']=self.goal.tolist() if self.goal is not None else None
        if self.goal is None:return self.no_station_result(grid,pose,target,time_s,info)
        remaining=float(np.linalg.norm(self.goal[:2]-pose[:2]));info['goal_distance_m']=remaining
        pocket=RotationPocket(grid)
        if self.station_phase=='travel':
            if not self.turn_clear(grid,self.goal,self.station_heading):
                self.replan(grid,pose,target,time_s)
                return self.output([0.,0.],'station_rotation_space_changed_replan',info)
            if remaining<self.config['waypoints']['arrival_tolerance_m']:
                if not self.turn_clear(grid,pose,target_heading,reserve=False):
                    self.replan(grid,pose,target,time_s)
                    return self.output([0.,0.],'actual_stop_has_no_rotation_space',info)
                self.station_phase='settle';self.station_started=time_s
                return self.output([0.,0.],'brake_at_observation_station',info)
            self.controller.last_command=self.last_command.copy()
            if remaining<.3:
                command=self.position_command(pose,remaining)
                if checker.controls(pose,command[None],.25):control={'reason':'station_position_feedback'}
                else:command,control=self.controller.command(grid,pose,self.path_se2,self.goal)
            else:command,control=self.controller.command(grid,pose,self.path_se2,self.goal)
            self.controller_preview=self.controller.preview.copy();info.update(control)
            if command.any():self.blocked_start=None
            elif self.blocked_start is None:self.blocked_start=time_s
            elif time_s-self.blocked_start>1. and time_s-self.last_plan>1.:self.replan(grid,pose,target,time_s)
            return self.output(command,control['reason'],info)
        if not self.turn_clear(grid,pose,target_heading,reserve=False):
            self.replan(grid,pose,target,time_s)
            return self.output([0.,0.],'station_rotation_space_changed_replan',info)
        if self.station_phase=='settle':
            if time_s-self.station_started<self.config['waypoints']['settle_s']:return self.output([0.,0.],'station_braking',info)
            self.station_phase='align'
        if self.station_phase in ('align','reacquire'):
            error=wrap(self.reacquire_heading-pose[2]) if self.station_phase=='reacquire' else self.alignment_error(target,pose,time_s,bearing) if confirmed else wrap(self.goal[2]-pose[2])
            info['station_required_turn_heading_rad']=wrap(pose[2]+error)
            if not self.turn_clear(grid,pose,wrap(pose[2]+error),reserve=False):
                self.replan(grid,pose,target,time_s)
                return self.output([0.,0.],'required_target_turn_blocked_replan',info)
            if abs(error)>self.alignment_tolerance():return self.output(self.turn(checker,pose,error),'face_station_target_center',info)
            self.station_phase='observe';self.observe_started=time_s;self.station_checks=[]
            return self.output([0.,0.],'request_fresh_station_detection',info)
        if self.station_phase=='observe':
            checks=[(t,n) for t,n in self.station_checks if t>=self.observe_started]
            good=[t for t,n in checks if n and time_s-target.last_seen<.6]
            if confirmed and good and self.observation_alignment_needed(target,pose,time_s,bearing):
                self.station_phase='align';return self.output(self.turn(checker,pose,self.alignment_error(target,pose,time_s,bearing)),'refine_station_center_heading',info)
            if len(checks)>=2:
                if confirmed and len(good)>=2 and self.arrival_ready(target,pose,time_s,distance,bearing):
                    self.goal_role='precision';self.dock_refined=True;self.terminal=True
                    return self.output([0.,0.],'visual_approach_complete',info,terminal=True)
                if confirmed and not good and self.reacquire_index<6:
                    self.reacquire_index+=1
                    offset=(.35*((self.reacquire_index+1)//2))*(1 if self.reacquire_index%2 else -1)
                    self.reacquire_heading=wrap(pose[2]+bearing+offset);self.station_phase='reacquire'
                    return self.output([0.,0.],'station_reacquire_view',info)
                if self.directed():self.visited_stations.append((time_s,pose[:2].copy()));self.visited_stations=self.visited_stations[-20:]
                self.reacquire_index=0;self.replan(grid,pose,target,time_s)
                return self.output([0.,0.],'fresh_station_observation_replan',info)
            return self.output([0.,0.],'await_fresh_station_detection',info)
        raise RuntimeError('Unknown station phase '+self.station_phase)
