"""Continuous approach with bounded goal tolerance and revisable close geometry.

Only RGB/estimated target geometry, current C1 and estimated localization are
inputs. Reference endpoints remain evaluation-only. The ordinary body margin
is preserved; optional receiver-owned expiry bounds every normal command.
"""
import math
import time
import uuid
import numpy as np

from .arc_planner import ArcPlanner,checked_arc_prefix
from .checked_connections import checked_inspection_connection
from .clearance_recovery import RecoveryChecker
from .curvature_map import ArcChecker
from .curvature_navigator import CurvatureNavigator
from .depth_safety import clearance_escape
from .edge_alignment import EdgeAlignment
from .edge_parking import current_edge_parking
from .joint_docking import joint_docking_route
from .laser_front import confirm_laser_front,fit_laser_support_candidate,laser_pose_quality
from .metric_front import SOURCE
from .motion_lease import leased_motion_safe
from .planning_clearance import PlanningChecker
from .startup_survey import StartupSurvey
from .object_front import front_errors
from .trajectory_follower import TrajectoryFollower
from .v72_navigator import copy_front
from .v73_navigator import PursuitTarget
from .v75_navigator import V75Navigator
from .waypoint_navigator import wrap


class PracticalNavigator(V75Navigator):
    @property
    def practical(self):return self.config['practical_motion']

    def reset(self):
        super().reset();self.follower=TrajectoryFollower(self.config)
        self.command_epoch=uuid.uuid4().hex;self.practical_phase='survey'
        self.practical_goal=None;self.practical_stop_started=None;self.practical_observe_started=None
        self.near_geometry_updates=0;self.geometry_update_time=-math.inf;self.geometry_proposals=[]
        self.route_blocked_since=None;self.route_check_time=-math.inf;self.practical_plan_time=-math.inf
        self.practical_replans=0;self.practical_geometry_replans=0;self.practical_stop_count=0
        self.planning_samples=[];self.practical_last_progress=None;self.practical_progress_pose=None
        self.latest_geometry=None;self.stopped_heading=None
        self.command_issued_at=None
        self.laser_support_installed=False;self.practical_visual_corrections=0
        self.practical_recovery_probes=0;self.last_clearance_probe=-math.inf
        self.verified_range_seen=False;self.retired_support_hypotheses=0
        self.search_survey_started=None;self.search_survey_last_yaw=None;self.search_survey_angle=0.
        self.search_survey_count=0
        self.range_verification_required=False;self.bearing_observe_started=None;self.bearing_observations=[]
        self.scan_recovery_pending=False;self.scan_recovery_started=None;self.scan_recovery_brakes=0
        self.support_goal_handoffs=0
        self.verified_axis_handoffs=0
        self.depth_guard_floor=0.;self.depth_guard_axis_installed=False;self.depth_guard_target_xy=None
        self.edge_alignment=EdgeAlignment(self.config);self.edge_position_corrections=0
        self.edge_geometry_replans=0;self.edge_correction_attempts=0
        self.edge_current_pose_captures=0
        self.edge_failed_joint_routes=0
        self.startup_survey=StartupSurvey(self.config)
        self.commanded_distance_m=self.commanded_reverse_m=0.

    def update_actuator_velocity(self,t):
        if self.actuator_time is None:
            self.actuator_velocity=self.last_command.copy();self.actuator_time=t;return
        acceleration=np.array([self.config['execution']['linear_acceleration_m_s2'],
            self.config['execution']['angular_acceleration_rad_s2']])
        expiry=(self.command_issued_at+self.config['execution']['command_lease_s']
            if self.command_issued_at is not None else self.actuator_time)
        if self.startup_survey.observation.settings.get('command_odometry_budget'):
            # Integrate the same receiver ramp used by every native lease.
            # Per-frame ICP norm sums are positively biased even for tiny
            # jitter; they are not wheel travel or commanded path length.
            clock=self.actuator_time;velocity=self.actuator_velocity.copy()
            tick=1./self.config['execution']['control_hz']
            delta=np.asarray(self.config['execution']['max_command_delta_per_control'])
            while clock<t-1e-9:
                interval=min(tick,t-clock)
                desired=self.last_command if clock<expiry-1e-9 else np.zeros(2)
                velocity+=np.clip(desired-velocity,-delta*interval/tick,delta*interval/tick)
                self.commanded_distance_m+=abs(float(velocity[0]))*interval
                self.commanded_reverse_m+=max(0.,-float(velocity[0]))*interval
                clock+=interval
        active=max(0.,min(t,expiry)-self.actuator_time)
        self.actuator_velocity+=np.clip(self.last_command-self.actuator_velocity,-acceleration*active,acceleration*active)
        braking=max(0.,t-max(self.actuator_time,expiry))
        self.actuator_velocity+=np.clip(-self.actuator_velocity,-acceleration*braking,acceleration*braking)
        self.actuator_time=t

    def command_checker(self,grid):return RecoveryChecker(grid)

    def parking_turn_clear(self,grid,pose,heading,*,reserve=True):
        checker=RecoveryChecker(grid);delta=wrap(heading-pose[2])
        # Reserve the actual turn and a small heading wiggle at the ordinary
        # margin, rather than adding a second blanket future XY inflation.
        wiggle=.04;lo,hi=min(0.,delta-wiggle),max(0.,delta+wiggle)
        q=np.tile(np.asarray(pose,float),(max(2,int(math.ceil((hi-lo)/.04))+1),1))
        q[:,2]+=np.linspace(lo,hi,len(q))
        return bool(checker.batch_poses(q,require_known=True).all())

    def station_detection_due(self,t):
        if self.practical.get('stopped_station_images'):
            self.update_actuator_velocity(t)
            if np.max(abs(self.safety_velocity))>.005:return False
        return bool(self.station_phase=='observe' and t-self.last_station_check>=.3-1e-8)

    def record_station_detection(self,t,count,*,accepted=True):
        if t<=self.last_station_check:raise ValueError('Station observations must increase')
        self.last_station_check=t;self.station_checks.append((float(t),int(count) if accepted else 0))

    def refresh_geometry(self,grid,geometry,target,t):
        if self.config['geometry']['backend']=='laser_icp':
            return self.refresh_laser_support(geometry,target,t)
        hint=target.pursuit(t)
        if target.confirmed(t) or hint is not None:
            # Reuse semantic-instance/support association, without entering the
            # previous inspection/late-creep/recovery-budget state machines.
            self.prepare_support_front(grid,self._pose,target,hint,t,geometry=geometry)
            planning=PursuitTarget(target,hint,self.boundary_front)
            self.update_axis(planning,t)
        self.update_terminal_front(geometry,target,t)
        front=self.metric_confirmation if self.metric_installed else self.laser_front or self.axis_anchor
        if (front is not None and not self.metric_installed and self.precision_quality_good
                and np.linalg.norm(front['center_xy']-self._pose[:2])<1.5):
            measured=fit_laser_support_candidate(front,geometry,self.config,t,normal_radius_m=.20)
            if measured is not None:
                front=measured;self.laser_front=copy_front(front)
                seed=self.axis_anchor
                if seed is not None:
                    shift=float(np.linalg.norm(front['center_xy']-seed['center_xy']))
                    angle=abs(wrap(front['heading_rad']-seed['heading_rad']))
                    self.geometry_proposals.append((t,copy_front(front)))
                    self.geometry_proposals=self.geometry_proposals[-3:]
                    stable=(len(self.geometry_proposals)>=2 and
                        np.linalg.norm(self.geometry_proposals[-2][1]['center_xy']-front['center_xy'])<.035)
                    if stable and (shift>.025 or angle>.04) and t-self.geometry_update_time>=.5:
                        self.axis_anchor=self.parking_geometry_anchor=copy_front(front)
                        self.geometry_update_time=t;self.near_geometry_updates+=1
                        # Small corrections change the reference surface, not
                        # the destination every frame. Only a material shift
                        # can request another travel route before the stop.
                        if shift>.08 and self.practical_phase=='travel' and self.parking:
                            self.goal=None;self.practical_geometry_replans+=1
        self.latest_geometry=copy_front(front) if front is not None else None

    def refresh_laser_support(self,geometry,target,t):
        front=target.support_front(geometry,t)
        if self.edge_alignment.observe(front,target,t,self.precision_quality_good,
                allow_revision=self.practical_phase=='travel'):
            self.goal=None;self.follower.reset();self.parking=False
            self.edge_geometry_replans+=1;self.practical_geometry_replans+=1
            self.edge_failed_joint_routes=0
        if self.depth_guard_target_xy is not None and getattr(target,'object_position_verified',False):
            self.depth_guard_target_xy=target.center[:2].copy()
        if getattr(target,'object_position_verified',False) and not self.verified_range_seen:
            self.verified_range_seen=True
            if self.axis_anchor is not None and np.linalg.norm(target.center[:2]-self.axis_anchor['center_xy'])>.70:
                # A first independent range fix can retire an unrelated
                # foreground support. Ordinary scan jitter cannot do this.
                self.axis_anchor=self.latest_geometry=self.laser_front=self.boundary_front=None
                self.parking_geometry_anchor=None;self.laser_support_installed=False
                self.goal=None;self.follower.reset();self.parking=False
                self.practical_phase='travel';self.station_phase='travel';self.station_checks=[]
                self.retired_support_hypotheses+=1;self.practical_geometry_replans+=1
                self.edge_failed_joint_routes=0
        if front is None:
            settings=self.config.get('target_depth',{})
            if (self.depth_guard_axis_installed and self.latest_geometry is not None
                    and t-self.latest_geometry.get('range_sensor_time_s',-1e6)<=settings['orientation_memory_s']
                    and 0.<=t-getattr(target,'visual_last_seen',-1e6)<.6):
                # Reuse only the measured world orientation. Current C1 still
                # checks every command, and two current stopped RGB images are
                # required. Never rewrite the old scan timestamp as fresh.
                self.latest_geometry=copy_front(self.latest_geometry)
                self.latest_geometry['orientation_reused_from_C1']=True
                return
            if self.latest_geometry is not None and t-self.latest_geometry.get('range_sensor_time_s',-1e6)>.3:
                self.latest_geometry=None;self.laser_front=None
            return
        if self.edge_alignment.enabled and self.edge_alignment.locked is not None:
            # Preserve the selected pose through ordinary raw fits. Current
            # scans still enter the command/braking checker on every step.
            self.latest_geometry=self.laser_front=copy_front(front)
            self.boundary_front=copy_front(front)
            return
        if front.get('support_position_verified') and not self.support_goal_handoffs:
            self.support_goal_handoffs+=1
            if self.range_verification_required:
                self.goal=None;self.follower.reset()
        if self.axis_anchor is None:self.axis_anchor=copy_front(front)
        if front.get('geometry_ready') and not self.laser_support_installed:
            self.axis_anchor=copy_front(front);self.laser_support_installed=True
            self.goal=None;self.follower.reset()
        reference=self.axis_anchor
        shift=float(np.linalg.norm(front['center_xy']-reference['center_xy']))
        angle=abs(wrap(front['heading_rad']-reference['heading_rad']))
        self.geometry_proposals.append((t,copy_front(front)));self.geometry_proposals=self.geometry_proposals[-3:]
        stable=(len(self.geometry_proposals)>=2
            and np.linalg.norm(self.geometry_proposals[-2][1]['center_xy']-front['center_xy'])<.04
            and abs(wrap(self.geometry_proposals[-2][1]['heading_rad']-front['heading_rad']))<.10)
        guard_handoff=bool(front.get('depth_guard_active') and not self.depth_guard_axis_installed
            and stable and self.precision_quality_good and getattr(target,'object_position_verified',False)
            and angle<=.25)
        if front.get('depth_guard_active'):
            self.depth_guard_floor=float(front['minimum_target_standoff_m'])
            self.depth_guard_target_xy=target.center[:2].copy()
        verified_handoff=(self.config.get('laser_targeting',{}).get('replace_provisional_axis')
            and getattr(target,'object_position_verified',False)
            and front.get('center_source')=='verified_RGB_position_projected_to_C1_support'
            and not self.verified_axis_handoffs and stable and self.precision_quality_good
            and angle<=.25 and abs((front['center_xy']-reference['center_xy'])@front['normal_xy'])<=.10)
        if verified_handoff or guard_handoff:
            if guard_handoff:self.depth_guard_axis_installed=True
            self.axis_anchor=copy_front(front);self.verified_axis_handoffs+=1
            self.geometry_update_time=t;self.near_geometry_updates+=1
            if shift>.08 or angle>.10:
                self.goal=None;self.follower.reset();self.parking=False
                self.practical_geometry_replans+=1
                if self.practical_phase in ('settle','align','verify') and shift>.15:
                    # One material position correction can replace an old
                    # provisional stop; tiny terminal errors cannot do this.
                    self.practical_phase='travel';self.station_phase='travel';self.station_checks=[]
        elif (self.precision_quality_good and stable and t-self.geometry_update_time>=.5
                and (shift>.025 or angle>.04) and shift<=.25 and angle<=.25):
            accepted=copy_front(front)
            accepted['measured_center_xy']=front['center_xy'].copy();accepted['measured_normal_xy']=front['normal_xy'].copy()
            accepted['center_xy']=.5*reference['center_xy']+.5*front['center_xy']
            normal=.5*reference['normal_xy']+.5*front['normal_xy'];normal/=np.linalg.norm(normal)
            accepted['normal_xy']=normal;accepted['heading_rad']=math.atan2(-normal[1],-normal[0])
            self.axis_anchor=accepted;self.geometry_update_time=t;self.near_geometry_updates+=1
            if shift>.10 and self.practical_phase=='travel' and self.parking:
                self.goal=None;self.practical_geometry_replans+=1
        # Keep the chosen world axis through scan/mask jitter, while retaining
        # the current range/semantic timestamps and the original raw fit.
        current=copy_front(front);current['measured_center_xy']=front['center_xy'].copy()
        current['measured_normal_xy']=front['normal_xy'].copy()
        for key in ('center_xy','normal_xy','heading_rad'):current[key]=copy_front(self.axis_anchor)[key]
        current['goal_anchor_source']=self.axis_anchor.get('center_source')
        self.latest_geometry=self.laser_front=self.parking_geometry_anchor=current
        self.boundary_front=copy_front(current)

    def goal_candidates(self,grid,pose,front):
        settings=self.config['axis_docking'];normal=np.asarray(front['normal_xy'])
        tangent=np.array([-normal[1],normal[0]]);center=np.asarray(front['center_xy'])
        rows=[];minimum=min(settings['standoffs_m'])
        floor=max(self.depth_guard_floor,front.get('minimum_target_standoff_m',0.))
        for distance in settings['standoffs_m']:
            if distance<floor:continue
            laterals=(0.,-.025,.025) if front.get('edge_alignment_confirmed') else (0.,-.06,.06,-.10,.10)
            for lateral in laterals:
                xy=center+distance*normal+lateral*tangent
                rows.append(np.r_[xy,front['heading_rad'],2.*(distance-minimum)+3.*abs(lateral)])
        if not rows:return np.empty((0,4))
        rows=np.asarray(rows);checker=PlanningChecker(grid)
        if self.depth_guard_target_xy is not None:
            separation=(rows[:,:2]-self.depth_guard_target_xy)@normal
            rows=rows[separation>=self.depth_guard_floor-1e-8]
        valid=checker.batch_poses(rows[:,:3],require_known=True)
        rows=rows[valid]
        if not len(rows):return rows.reshape(-1,4)
        order=np.argsort(rows[:,3]+.15*np.linalg.norm(rows[:,:2]-pose[:2],axis=1))
        return rows[order[:18]]

    def plan_practical(self,grid,pose,target,t):
        started=time.perf_counter();front=self.latest_geometry
        if self.edge_alignment.enabled:front=self.edge_alignment.front(t)
        available=target.confirmed(t) or target.pursuit(t) is not None
        self.parking=False;selected=None;complete=False
        path=np.empty((0,3));info={};budget=self.practical['planner_budget_s']
        buffered=bool(PlanningChecker(grid).batch_poses([pose],require_known=True).all())
        factory=PlanningChecker if buffered else RecoveryChecker
        bearing_mode=self.config.get('laser_targeting',{}).get('bearing_waypoints',False)
        if (bearing_mode and available and (not target.confirmed(t)
                or self.config.get('laser_targeting',{}).get('require_verified_approach'))):
            self.range_verification_required=True
        range_ready=(getattr(target,'object_position_verified',False)
            or front is not None and front.get('support_position_verified',False))
        range_pending=self.range_verification_required and not range_ready
        if bearing_mode and available and range_pending:
            from .bearing_navigation import bearing_observation_goals
            hint=target.bearing_hint(t)
            goals=(bearing_observation_goals(grid,pose,*hint,failed=self.bearing_observations,time_s=t)
                if hint is not None else np.empty((0,4)))
            self.goal_role='target_bearing_observation'
        elif available and front is not None and front.get('geometry_ready'):
            goals=self.goal_candidates(grid,pose,front)
            path,complete,info,selected=joint_docking_route(grid,pose,front,goals,
                budget_s=budget,lateral_limit_m=(self.edge_alignment.settings['route_lateral_tolerance_m']
                    if self.edge_alignment.enabled else self.practical['lateral_tolerance_m']),checker_factory=factory)
            if self.edge_alignment.enabled:
                self.edge_failed_joint_routes=0 if complete else self.edge_failed_joint_routes+1
            self.parking=bool(complete);self.goal_role='practical_docking' if complete else 'approach'
        elif available:
            center=target.center
            if center is None:center=target.pursuit(t)['center_xyz']
            from .boundary_docking import target_view_goals
            goals=target_view_goals(grid,pose,center,minimum_distance=.65,
                reserve_rotation=bearing_mode,checker_factory=PlanningChecker if bearing_mode else None,
                minimum_travel=.55 if bearing_mode else .3)
            self.goal_role='target_reobservation'
        else:
            goals=self.frontier_goals(grid,pose,t);self.goal_role='search'
        if bearing_mode and available and not self.parking and len(path)<2 and not len(goals):
            from .bearing_navigation import bearing_observation_goals
            hint=target.bearing_hint(t)
            if hint is not None:
                goals=bearing_observation_goals(grid,pose,*hint,failed=self.bearing_observations,time_s=t)
                self.goal_role='target_bearing_observation'
        if not self.parking and len(path)<2:
            primary_info=dict(info)
            route=checked_inspection_connection(grid,pose,goals,checker_factory=factory) if len(goals) else None
            if route is not None:path,complete,info,selected=route
            else:
                remaining=max(.02,budget-(time.perf_counter()-started))
                path,complete,info,selected=self.planner.plan(grid,pose,goals,
                    require_goal_turn=False,budget_s=remaining,checker_factory=factory)
            if primary_info:info=dict(info,primary_joint_attempt=primary_info)
        # Keep an executable rolling prefix when a complete final route is not
        # yet known. It is still checked against the same ordinary body margin.
        if len(path)>1:
            path,rejected=checked_arc_prefix(factory(grid),path)
            if rejected is not None:complete=False;self.parking=False
        self.plan_id+=1;self.station_id+=1;self.practical_replans+=1
        self.last_plan=self.practical_plan_time=t;self.plan_start=pose.copy()
        self.path_se2=path;self.path=path[:,:2];self.follower.reset();self.plan_complete=bool(complete)
        self.goal=(np.asarray(selected)[:3].copy() if self.parking and selected is not None
            else path[-1].copy() if len(path)>1 else None)
        if self.parking:
            self.parking_anchor=self.goal.copy();self.parking_front=copy_front(front)
            self.docking_standoff=float((self.goal[:2]-front['center_xy'])@front['normal_xy'])
            if self.edge_alignment.enabled:self.edge_alignment.lock(front)
        self.using_target_view=bool(available and not self.parking)
        self.navigation_phase='fine_position' if self.parking else 'cruise'
        self.planning_wall_s=time.perf_counter()-started;self.planning_samples.append(self.planning_wall_s)
        self.plan_info=dict(info,complete=self.plan_complete,planning_total_wall_s=self.planning_wall_s,
            planner_budget_s=budget,practical_goal_region=True,ordinary_margin_m=grid.motion_margin,
            planning_margin_m=factory(grid).margin,planning_clearance_root_fallback=not buffered,
            object_range_used_for_view_goal=bool(getattr(target,'object_position_verified',False)) if bearing_mode else not range_pending,
            range_source=('SAM_mask_depth_at_C1_capture_pose' if getattr(target,'position_kind',None)=='SAM_mask_depth_with_C1_localization'
                and getattr(target,'object_position_verified',False)
                else 'independent_object_bearings' if getattr(target,'object_position_verified',False)
                else 'verified_multiview_C1_support' if front is not None and front.get('support_position_verified')
                else 'provisional_scan_height_support'))

    def parking_geometry(self,target,t):
        if self.edge_alignment.enabled and self.parking and self.precision_quality_good and target.confirmed(t):
            selected=self.edge_alignment.front(t)
            if selected is not None and self.edge_alignment.locked is not None:
                selected['reused_selected_parking_geometry']=True
                return selected
            return None
        if self.latest_geometry is not None:return self.latest_geometry
        reference=getattr(self,'parking_front',None)
        if (not self.practical.get('cached_parking_geometry') or not self.parking or reference is None
                or not reference.get('geometry_ready') or not self.precision_quality_good
                or not target.confirmed(t) or not getattr(target,'object_position_verified',False)
                or not 0.<=t-reference.get('range_sensor_time_s',-1e6)<=self.practical['parking_geometry_memory_s']):return None
        result=copy_front(reference);result['reused_selected_parking_geometry']=True
        return result

    def close_enough_to_stop(self,target):
        front=self.parking_geometry(target,self.time_s);pose=self._pose
        if self.edge_alignment.enabled and (front is None or not front.get('edge_alignment_confirmed')
                or self.edge_alignment.locked is None):return False
        if ((self.range_verification_required or self.config.get('laser_targeting',{}).get('require_verified_approach'))
                and not getattr(target,'object_position_verified',False)
                and not (front is not None and front.get('support_position_verified',False))):return False
        if (front is None or not front.get('geometry_ready') or not target.confirmed(self.time_s)
                or not self.precision_quality_good):return False
        if self.parking and self.goal is not None:
            distance=float(np.linalg.norm(pose[:2]-self.goal[:2]))
            remaining=self.remaining_practical_route(pose)
            if front.get('edge_alignment_confirmed'):
                tangent=np.array([-front['normal_xy'][1],front['normal_xy'][0]])
                if abs(float((pose[:2]-self.goal[:2])@tangent))>self.edge_alignment.settings['capture_lateral_tolerance_m']:
                    return False
            return distance<=self.practical['position_tolerance_m'] and remaining<=.22
        # A current, already reachable target vicinity can be used even when
        # an exact reserved station was unavailable. It cannot end exploration
        # without a confirmed identity, current pose and fresh final images.
        e=front_errors(front,pose,max(min(self.docking['standoffs_m']),self.depth_guard_floor))
        return bool(abs(e['lateral_m'])<=self.practical['lateral_tolerance_m']
            and -.03<=e['distance_error_m']<=self.practical['position_tolerance_m'])

    def remaining_practical_route(self,pose):
        path=self.path_se2
        if len(path)<2 or self.follower.cursor>=len(path)-1:return 0.
        k=self.follower.cursor
        return float(np.linalg.norm(path[k+1,:2]-pose[:2])+
            np.linalg.norm(np.diff(path[k+1:,:2],axis=0),axis=1).sum())

    def begin_stop(self,t):
        intended=self.goal.copy() if self.parking and self.goal is not None else self._pose.copy()
        if (self.practical.get('cached_parking_geometry') and self.latest_geometry is not None
                and not self.edge_alignment.enabled):
            self.parking_front=copy_front(self.latest_geometry)
        self.practical_phase='settle';self.station_phase='settle';self.parking=True;self.plan_complete=True
        self.practical_goal=intended;self.using_target_view=False
        self.practical_stop_started=t;self.practical_stop_count+=1
        self.station_checks=[];self.last_station_check=-math.inf

    def correct_edge_position(self,target,front,bearing,t):
        """At most one material forward-only correction, after stopped images.

        Change only the tangent coordinate from the fresh RGB ray. Depth's
        normal coordinate and the selected C1 orientation are preserved.
        A failed checked route terminates; it cannot trigger repeated search.
        """
        s=self.edge_alignment.settings
        if self.edge_correction_attempts>=s['maximum_position_corrections']:return None
        self.edge_correction_attempts+=1
        tangent=np.array([-front['normal_xy'][1],front['normal_xy'][0]])
        distance=float(np.linalg.norm(target.center[:2]-self._pose[:2]))
        if not np.isfinite(distance) or not .30<=distance<=3.:
            return self.output([0.,0.],'edge_position_correction_range_invalid',{},failure='edge_alignment_incompatible')
        visual=self._pose[:2]+distance*np.array([math.cos(bearing),math.sin(bearing)])
        shift=float((visual-front['center_xy'])@tangent)
        if not s['minimum_position_correction_m']<=abs(shift)<=s['maximum_position_correction_m']:
            return self.output([0.,0.],'edge_position_correction_unreliable',{},failure='edge_alignment_incompatible')
        corrected=copy_front(front);corrected['center_xy']=front['center_xy']+shift*tangent
        goals=self.goal_candidates(self._grid,self._pose,corrected);started=time.perf_counter()
        path,complete,info,selected=joint_docking_route(self._grid,self._pose,corrected,goals,
            budget_s=self.practical['planner_budget_s'],lateral_limit_m=s['route_lateral_tolerance_m'],
            checker_factory=PlanningChecker)
        self.planning_wall_s=time.perf_counter()-started;self.planning_samples.append(self.planning_wall_s)
        if not complete or selected is None:
            return self.output([0.,0.],'edge_position_correction_blocked',info,failure='edge_centerline_unreachable')
        self.edge_alignment.lock(corrected);self.parking_front=copy_front(corrected)
        self.path_se2=path;self.path=path[:,:2];self.goal=np.asarray(selected)[:3].copy()
        self.practical_goal=None;self.parking_anchor=self.goal.copy();self.follower.reset()
        self.plan_complete=self.parking=True;self.practical_phase=self.station_phase='travel'
        self.practical_stop_started=None;self.practical_observe_started=None
        self.station_checks=[];self.last_station_check=-math.inf
        self.practical_plan_time=self.last_plan=t;self.plan_id+=1;self.station_id+=1
        self.practical_replans+=1;self.edge_position_corrections+=1
        self.goal_role='practical_docking';self.plan_info=dict(info,edge_position_correction=True,
            correction_lateral_m=shift,planning_total_wall_s=self.planning_wall_s)
        return self.output([0.,0.],'one_checked_edge_position_correction',self.plan_info.copy())

    def finish_practical(self,target,t):
        front=self.parking_geometry(target,t)
        if front is None:
            return self.output([0.,0.],'waiting_for_close_target_geometry',{},
                failure='target_geometry_unavailable' if t-self.practical_stop_started>5. else None)
        visual_heading=bool(self.practical.get('visual_heading_for_depth_target')
            and getattr(target,'position_kind',None)=='SAM_mask_depth_with_C1_localization')
        edge_heading=bool(self.edge_alignment.enabled and front.get('edge_alignment_confirmed'))
        context=dict(reused_selected_parking_geometry=bool(front.get('reused_selected_parking_geometry')),
            selected_parking_geometry_source_time_s=front.get('range_sensor_time_s'),
            final_heading_source=('locked_C1_edge_with_bounded_RGB_trim' if edge_heading
                else 'RGB_target_bearing' if visual_heading else 'C1_support_heading'))
        if self.practical_phase=='settle':
            if np.max(abs(self.safety_velocity))>.005:
                return self.output([0.,0.],'practical_brake_at_goal_region',context)
            self.practical_phase='align';self.station_phase='align'
        if self.practical_phase=='align':
            # Prefer camera centering while keeping a reasonable frontal
            # posture. A small lateral offset is not a reason to shuttle.
            bearing=math.atan2(front['center_xy'][1]-self._pose[1],front['center_xy'][0]-self._pose[0])
            if visual_heading and target.center is not None:
                bearing=math.atan2(target.center[1]-self._pose[1],target.center[0]-self._pose[0])
            if 0.<=t-getattr(target,'visual_last_seen',-1e6)<.6:
                bearing=self._pose[2]+target.bearing_error(self._pose,t)
            desired=(bearing if visual_heading else front['heading_rad']+np.clip(wrap(bearing-front['heading_rad']),-.12,.12))
            if edge_heading:
                trim=self.edge_alignment.settings['maximum_visual_trim_rad']
                desired=front['heading_rad']+np.clip(wrap(bearing-front['heading_rad']),-trim,trim)
            error=wrap(desired-self._pose[2])
            if edge_heading:
                aligned=(abs(error)<=.04 and abs(wrap(front['heading_rad']-self._pose[2]))
                    <=self.edge_alignment.settings['heading_tolerance_rad'])
                fine_visual_trim=bool(self.edge_alignment.settings.get('visual_trim_fine_control')
                    and 0.<=t-getattr(target,'visual_last_seen',-1e6)<.6
                    and abs(wrap(bearing-self._pose[2]))>self.edge_alignment.settings['visual_bearing_tolerance_rad']
                    and abs(wrap(bearing-front['heading_rad']))
                        <self.edge_alignment.settings['visual_bearing_tolerance_rad']+trim-.004)
                if fine_visual_trim:aligned=False
            elif visual_heading:aligned=abs(error)<=self.practical['heading_tolerance_rad']
            elif self.practical.get('view_and_heading_deadband'):
                front_error=abs(wrap(front['heading_rad']-self._pose[2]))
                camera_error=abs(wrap(bearing-self._pose[2]))
                aligned=(front_error<=self.practical['heading_tolerance_rad']
                    and camera_error<=self.practical['visual_bearing_tolerance_rad'])
            else:aligned=abs(error)<=self.practical['heading_tolerance_rad']
            if not aligned:
                if t-self.practical_stop_started>self.practical['alignment_timeout_s']:
                    return self.output([0.,0.],'practical_alignment_exhausted',context,failure='final_alignment_blocked')
                if edge_heading and self.edge_alignment.settings.get('visual_trim_fine_control') and abs(error)<.08:
                    command=(np.zeros(2) if abs(self.safety_velocity[0])>.005
                        else np.array([0.,float(np.clip(2.*error,-.2,.2))]))
                    return self.output(command,'practical_fine_visual_heading_trim',context)
                return self.output(self.follower.turn(error,self.safety_velocity),'practical_single_heading_alignment',context)
            self.practical_phase='verify';self.station_phase='observe';self.practical_observe_started=t
            self.observe_started=t;self.station_checks=[];self.last_station_check=-math.inf
        checks=[stamp for stamp,n in self.station_checks if n and stamp>=self.practical_observe_started]
        e=front_errors(front,self._pose,self.docking_standoff or max(min(self.docking['standoffs_m']),self.depth_guard_floor))
        fresh=0.<=t-getattr(target,'visual_last_seen',-1e6)<.6
        bearing=abs(target.bearing_error(self._pose,t)) if target.center is not None else math.inf
        position=float(np.linalg.norm(self._pose[:2]-self.practical_goal[:2]))
        heading_good=(bearing<=self.practical['heading_tolerance_rad']+.06 if visual_heading
            else abs(e['heading_error_rad'])<=self.practical['heading_tolerance_rad']+.06)
        visual_tolerance=self.practical['visual_bearing_tolerance_rad']
        if edge_heading:
            heading_good=abs(e['heading_error_rad'])<=self.edge_alignment.settings['heading_tolerance_rad']
            visual_tolerance=self.edge_alignment.settings['visual_bearing_tolerance_rad']
        good=(position<=self.practical['position_tolerance_m']+.05 and heading_good
            and bearing<=visual_tolerance and fresh
            and np.max(abs(self.safety_velocity))<=.005)
        if edge_heading:
            tangent=np.array([-front['normal_xy'][1],front['normal_xy'][0]])
            lateral=abs(float((self._pose[:2]-self.practical_goal[:2])@tangent))
            good=good and lateral<=self.edge_alignment.settings['capture_lateral_tolerance_m']+.015
            context.update(edge_heading_error_rad=e['heading_error_rad'],edge_goal_lateral_error_m=lateral,
                edge_heading_tolerance_rad=self.edge_alignment.settings['heading_tolerance_rad'],
                edge_visual_bearing_tolerance_rad=visual_tolerance)
        info=dict(context,practical_position_error_m=position,practical_front_errors=e,
            practical_visual_bearing_error_rad=bearing if math.isfinite(bearing) else None,
            practical_current_visual=fresh,practical_stop_geometry_passed=bool(good))
        if (edge_heading and not good and fresh and len(set(checks))>=2
                and np.max(abs(self.safety_velocity))<=.005 and bearing>visual_tolerance
                and self.edge_correction_attempts<self.edge_alignment.settings['maximum_position_corrections']):
            return self.correct_edge_position(target,front,self._pose[2]+target.bearing_error(self._pose,t),t)
        if (not good and fresh and checks and self.practical.get('single_visual_heading_correction')
                and self.practical_visual_corrections<1
                and not edge_heading
                and (bearing>visual_tolerance
                    or (not visual_heading and abs(e['heading_error_rad'])>self.practical['heading_tolerance_rad']+.06)
                    or (visual_heading and not heading_good))):
            self.practical_visual_corrections+=1;self.practical_phase='align';self.station_phase='align'
            self.practical_stop_started=t;self.station_checks=[]
            return self.output([0.,0.],'practical_one_current_image_heading_correction',info)
        if len(set(checks))>=2 and good:
            self.terminal=True;self.goal_role='practical_stop'
            return self.output([0.,0.],'practical_target_reached_and_visible',info,terminal=True)
        if t-self.practical_observe_started>self.practical['verification_timeout_s']:
            return self.output([0.,0.],'practical_observation_exhausted',info,failure='target_not_reacquired')
        return self.output([0.,0.],'practical_confirm_current_target_view',info)

    def begin_search_survey(self,t):
        self.search.failed.append((t,self._pose[:2].copy()))
        self.search_survey_started=t;self.search_survey_last_yaw=self._pose[2];self.search_survey_angle=0.
        self.search_survey_count+=1;self.practical_phase='search_survey';self.goal=None;self.follower.reset()

    def search_survey(self,target,t):
        if target.confirmed(t) or target.pursuit(t) is not None:
            self.practical_phase='travel';self.goal=None
            return self.output([0.,0.],'target_hint_interrupts_waypoint_survey',{})
        delta=wrap(self._pose[2]-self.search_survey_last_yaw)
        self.search_survey_angle+=delta;self.search_survey_last_yaw=self._pose[2]
        if abs(self.search_survey_angle)>=2*math.pi-.12 or t-self.search_survey_started>14.:
            self.practical_phase='travel';self.goal=None
            return None
        if abs(self.safety_velocity[0])>.005:
            return self.output([0.,0.],'brake_before_waypoint_survey',{})
        return self.output([0.,.7],'observe_from_reserved_search_waypoint',{})

    def step(self,grid,geometry,target,t):
        self.update_actuator_velocity(t);self.time_s=t;self._grid=grid
        base=geometry.map_from_base;self._pose=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
        self.actual_target=self._raw_target=target
        if self.terminal:return self.output([0.,0.],'practical_target_reached_and_visible',{},terminal=True)
        if self.exit_failure is not None:return self.output([0.,0.],self.exit_failure[0],{},failure=self.exit_failure[1])
        if not geometry.tracked:
            if self.lost_since is None:self.lost_since=t
            return self.output([0.,0.],'localization_lost',{},failure='localization_lost' if t-self.lost_since>5. else None)
        self.lost_since=None;self.precision_quality_good=laser_pose_quality(geometry,t,self.docking)
        self.startup_scan_time=getattr(geometry,'lidar_time_s',-math.inf)
        self.pursuit_active=target.confirmed(t) or target.pursuit(t) is not None
        if self.clearance_recovery.active:
            command,reason=self.clearance_recovery.command(grid,self._pose,t)
            return self.output(command,reason,dict(recovery_hard_margin_m=self.clearance_recovery.margin))
        if self.scan_recovery_pending:
            info=dict(recovery_hard_margin_m=self.practical['scan_stop_margin_m'])
            if np.max(abs(self.safety_velocity))>.005:
                return self.output([0.,0.],'current_scan_controlled_stop',info)
            resume=(PlanningChecker(grid) if self.practical.get('buffered_scan_recovery') else RecoveryChecker(grid))
            if resume.batch_poses([self._pose],require_known=True).all():
                self.scan_recovery_pending=False;self.goal=None;self.follower.reset()
            elif self.clearance_recovery.plan(grid,self._pose,t):
                self.scan_recovery_pending=False;self.goal=None;self.follower.reset()
                return self.output([0.,0.],'current_scan_stop_then_forward_clearance',
                    dict(recovery_hard_margin_m=self.clearance_recovery.margin))
            elif t-self.scan_recovery_started>2.:
                return self.output([0.,0.],'current_scan_clearance_exhausted',info,failure='clearance_recovery_exhausted')
            else:return self.output([0.,0.],'current_scan_wait_for_stopped_clearance',info)
        geometry_refreshed=False
        if not self.scan_complete:
            if self.startup_survey.enabled:
                self.refresh_geometry(grid,geometry,target,t);geometry_refreshed=True
                result=self.startup_survey.step(self,grid,self._pose,target,t)
            else:result=self._startup(grid,self._pose,t)
            if result is not None:return result
            self.practical_phase='travel';self.station_phase='travel'
        if not geometry_refreshed:self.refresh_geometry(grid,geometry,target,t)
        if self.practical_phase in ('settle','align','verify'):return self.finish_practical(target,t)
        if self.practical_phase=='search_survey':
            result=self.search_survey(target,t)
            if result is not None:return result
        if self.practical_phase=='bearing_observe':
            if (not getattr(target,'object_position_verified',False)
                    and t-self.bearing_observe_started<1.5):
                return self.output([0.,0.],'current_image_at_bearing_viewpoint',{})
            self.practical_phase='travel';self.goal=None
        if (self.goal_role=='target_bearing_observation' and self.goal is not None and self.plan_complete
                and self.follower.cursor>=len(self.path_se2)-1):
            self.practical_phase='bearing_observe';self.bearing_observe_started=t
            self.bearing_observations.append((t,self._pose[:2].copy()));self.goal=None;self.follower.reset()
            return self.output([0.,0.],'settle_at_bearing_viewpoint',{})
        reached_search=(self.practical.get('waypoint_camera_survey') and not self.pursuit_active
            and self.goal_role=='search' and self.goal is not None and self.plan_complete
            and self.follower.cursor>=len(self.path_se2)-1)
        if reached_search:
            self.begin_search_survey(t)
            return self.output([0.,0.],'begin_reserved_search_waypoint_survey',{})
        self.practical_phase='travel';self.station_phase='travel';self.mode='approach' if self.pursuit_active else 'explore'
        if (self.edge_alignment.enabled and self.edge_alignment.settings.get('current_pose_capture')
                and not self.parking and self.edge_failed_joint_routes
                    >=self.edge_alignment.settings.get('current_pose_after_failed_routes',0)):
            started=time.perf_counter();front=self.edge_alignment.front(t)
            certificate=current_edge_parking(self,grid,self._pose,target,t,front,
                standoff_slack_m=self.edge_alignment.settings['capture_standoff_slack_m'])
            if certificate is not None:
                # Already at a compatible known-free centerline pose. Reserve
                # the real braking endpoint and full final turn, then reuse
                # the normal settle/align/current-image verification states.
                self.edge_alignment.lock(front);self.parking_front=copy_front(front)
                self.goal=certificate['goal'].copy();self.parking_anchor=self.goal.copy()
                self.docking_standoff=certificate['standoff_m'];self.parking=self.plan_complete=True
                self.path_se2=np.empty((0,3));self.path=np.empty((0,2));self.follower.reset()
                self.goal_role='practical_docking';self.navigation_phase='fine_position'
                self.plan_id+=1;self.station_id+=1;self.practical_replans+=1;self.edge_current_pose_captures+=1
                self.practical_plan_time=self.last_plan=t;self.planning_wall_s=time.perf_counter()-started
                self.planning_samples.append(self.planning_wall_s)
                self.plan_info=dict(planner='checked_current_pose_braking_and_final_turn',complete=True,
                    full_sweep_checked=True,planning_total_wall_s=self.planning_wall_s,
                    failed_joint_routes_before_capture=self.edge_failed_joint_routes,
                    current_pose_capture={k:v.tolist() if hasattr(v,'tolist') else v for k,v in certificate.items()})
                self.begin_stop(t)
                return self.output([0.,0.],'checked_current_edge_parking_capture',dict(self.plan_info))
        if self.close_enough_to_stop(target):
            self.begin_stop(t);return self.output([0.,0.],'practical_goal_region_capture',{})
        need=self.goal is None or self.follower.cursor>=len(self.path_se2)-1
        if need and t-self.practical_plan_time>=self.practical['minimum_replan_interval_s']:
            self.plan_practical(grid,self._pose,target,t)
        if self.goal is None:
            if self.route_blocked_since is None:self.route_blocked_since=t
            if (self.practical.get('bounded_blocked_recovery') and t-self.route_blocked_since>.6
                    and np.max(abs(self.safety_velocity))<=.005 and self.practical_recovery_probes<2
                    and t-self.last_clearance_probe>=1.):
                self.practical_recovery_probes+=1;self.last_clearance_probe=t
                if self.clearance_recovery.plan(grid,self._pose,t):
                    self.follower.reset()
                    return self.output([0.,0.],'brake_before_bounded_clearance_trajectory',
                        dict(recovery_hard_margin_m=self.clearance_recovery.margin))
            if t-self.route_blocked_since>self.practical['blocked_timeout_s']:
                return self.output([0.,0.],'no_reachable_practical_route',{},failure='docking_route_blocked')
            return self.output([0.,0.],'waiting_for_updated_local_map',{})
        command,info=self.follower.command(self._pose,self.path_se2,self.safety_velocity,parking=True)
        self.controller_preview=self.follower.preview.copy()
        if info['reason'] in ('trajectory_tracking_deviation','nonforward_trajectory_rejected'):
            self.goal=None
        return self.output(command,info['reason'],info)

    def output(self,command,reason,info,*,failure=None,terminal=False):
        incoming_failure=failure
        previous=self.safety_velocity.copy();command=np.asarray(command,float).copy()
        if failure:command[:]=0.
        original=command.copy();margin=None;passed=True;model='receiver_expiry_discrete_acceleration_and_full_braking'
        egress_certificate=None
        reverse_authorized=False
        startup_reverse_enabled=(self.startup_survey.reverse.enabled or self.startup_survey.observation.enabled)
        if startup_reverse_enabled and self._grid is None and command[0]<0.:
            command[:]=0.
        if self._grid is not None:
            checker=(ArcChecker(self._grid) if not self.scan_complete else RecoveryChecker(self._grid))
            egress=self.startup_survey.egress_checker(self._grid) if not self.scan_complete else None
            if egress is not None:
                checker=egress;egress_certificate=egress.certificate()
                if self.startup_survey.stage=='scan_stop':command[:]=0.
                if command[0]<0.:
                    reverse_authorized=self.startup_survey.reverse_permitted(
                        checker,self._pose,previous,command,self.time_s,reason)
                    if not reverse_authorized:command[:]=0.
                if command[0]>egress.settings['maximum_speed_m_s']:
                    command*=egress.settings['maximum_speed_m_s']/command[0]
            if startup_reverse_enabled and command[0]<0. and not reverse_authorized:
                command[:]=0.
            if 'recovery_hard_margin_m' in info and not reverse_authorized:
                checker.margin=float(info['recovery_hard_margin_m'])
            if egress is not None:egress_certificate=egress.certificate()
            if reason in ('startup_clearance_escape','search_clearance_escape'):
                checker.margin=self.safety['escape_hard_margin_m']
                info['recovery_hard_margin_m']=checker.margin
            margin=checker.margin
            selected=None
            for factor in (1.,.7,.4):
                candidate=command*factor
                if reason in ('startup_clearance_escape','search_clearance_escape') and not clearance_escape(
                        self._grid,self._pose,candidate,previous=previous):continue
                if leased_motion_safe(checker,self._pose,previous,candidate):selected=candidate;break
            if selected is None:
                command[:]=0.;passed=leased_motion_safe(checker,self._pose,previous,command)
                reason='practical_live_laser_brake'
                startup_stop=(self.startup_survey.enabled and not self.scan_complete
                    and self.startup_survey.settings.get('current_scan_stop_recovery'))
                stop_count=self.startup_survey.controlled_stops if startup_stop else self.scan_recovery_brakes
                if (not passed and not incoming_failure and startup_stop
                        and self.startup_survey.certified_brake.allows(self._grid,self._pose,previous,
                            self.time_s,getattr(self,'startup_scan_time',-math.inf),
                            getattr(self,'precision_quality_good',False))):
                    passed=True;terminal=False
                    model='previous_checked_early_brake_with_bounded_C1_pose_correction'
                    reason='startup_certified_lease_stop'
                    info['startup_retained_brake_certificate']=self.startup_survey.certified_brake.info.copy()
                    self.startup_survey.observation.activate(self._pose,self.time_s)
                    self.startup_survey.stage=self.startup_survey.observation.stage
                if (not passed and not incoming_failure and self.practical.get('current_scan_stop_recovery')
                        and (self.scan_complete or startup_stop) and stop_count<2
                        and 'recovery_hard_margin_m' not in info):
                    stop_checker=(ArcChecker(self._grid) if startup_stop else RecoveryChecker(self._grid))
                    if (startup_stop and self.startup_survey.egress.get('enabled')
                            and self.startup_survey.egress_anchor is not None):
                        from .startup_egress import StartupEgressChecker
                        stop_checker=StartupEgressChecker(self._grid,self.startup_survey.egress_anchor)
                    stop_checker.margin=self.practical['scan_stop_margin_m']
                    if leased_motion_safe(stop_checker,self._pose,previous,[0.,0.]):
                        if startup_stop:self.startup_survey.controlled_stop(self.time_s)
                        else:
                            self.scan_recovery_brakes+=1
                            self.scan_recovery_pending=True;self.scan_recovery_started=self.time_s
                            self.practical_phase='travel';self.station_phase='travel';self.goal=None;self.follower.reset()
                        margin=stop_checker.margin;info['recovery_hard_margin_m']=margin;passed=True;terminal=False
                        egress_certificate=stop_checker.certificate() if hasattr(stop_checker,'certificate') else None
                        reason='startup_current_scan_controlled_stop' if startup_stop else 'current_scan_controlled_stop'
                if not passed:failure=failure or 'practical_braking_blocked';terminal=False
                if self.practical_phase=='travel':
                    if self.route_blocked_since is None:self.route_blocked_since=self.time_s
                    if self.time_s-self.route_blocked_since>.6:self.goal=None
            else:
                command=selected
                if np.any(command):self.route_blocked_since=None
            if (passed and np.any(command) and not failure and egress is not None
                    and self.startup_survey.observation.settings.get('retain_certified_brake')
                    and getattr(self,'precision_quality_good',False)):
                self.startup_survey.certified_brake.remember(self._pose,previous,command,self.time_s)
        if failure:
            self.startup_survey.reverse.active=False
            self.startup_survey.reverse.offered_at=None
            self.startup_survey.observation.cancel()
            command[:]=0.;terminal=False;self.terminal=False;self.exit_failure=(reason,failure)
        if terminal and np.any(command):raise ValueError('Terminal command must be zero')
        phase=1 if not self.scan_complete else (3 if self.terminal or self.practical_phase in ('settle','align','verify')
            or self.plan_info.get('edge_position_correction') else 2)
        info.update(practical_phase=self.practical_phase,station_phase=self.station_phase,
            task_stage=dict(index=phase,name={1:'startup_viewpoint_and_panorama',
                2:'explore_and_navigate',3:'target_centerline_alignment'}[phase]),
            startup_egress_certificate=egress_certificate,
            station_id=self.station_id,parking_goal=self.parking,semantic_goal_region_captured=False,
            practical_motion_active=True,metric_facade_installed=self.metric_installed,
            target_reobservation_goal=self.using_target_view,selected_standoff_m=self.docking_standoff,
            navigation_phase=self.navigation_phase,goal_role=self.goal_role,
            practical_stop_count=self.practical_stop_count,practical_replans=self.practical_replans,
            practical_visual_corrections=self.practical_visual_corrections,
            edge_alignment=self.edge_alignment.diagnostics(self.time_s),
            edge_position_corrections=self.edge_position_corrections,edge_correction_attempts=self.edge_correction_attempts,
            edge_geometry_replans=self.edge_geometry_replans,
            edge_current_pose_captures=self.edge_current_pose_captures,
            edge_failed_joint_routes=self.edge_failed_joint_routes,
            practical_recovery_probes=self.practical_recovery_probes,
            retired_support_hypotheses=self.retired_support_hypotheses,
            object_range_verification_required=self.range_verification_required,
            verified_support_goal_handoffs=self.support_goal_handoffs,
            verified_axis_handoffs=self.verified_axis_handoffs,
            target_depth_guard_standoff_floor_m=self.depth_guard_floor,
            target_depth_guard_axis_installed=self.depth_guard_axis_installed,
            bearing_viewpoints_observed=len(self.bearing_observations),
            current_scan_recovery_pending=self.scan_recovery_pending,current_scan_controlled_stops=self.scan_recovery_brakes,
            search_waypoint_surveys=self.search_survey_count,search_survey_angle_rad=self.search_survey_angle,
            adaptive_startup=self.startup_survey.diagnostics(),
            startup_execution_odometry=dict(distance_m=self.commanded_distance_m,
                reverse_m=self.commanded_reverse_m,source='receiver_discrete_command_model'),
            support_boundary_front=({k:v.tolist() if hasattr(v,'tolist') else v
                for k,v in self.latest_geometry.items()} if self.latest_geometry is not None else None),
            near_geometry_updates=self.near_geometry_updates,geometry_triggered_replans=self.practical_geometry_replans,
            planning_total_wall_s=self.planning_wall_s,station_detection_times_s=[s for s,n in self.station_checks],
            station_detection_counts=[n for s,n in self.station_checks],safety_previous_velocity_vw=previous.tolist(),
            safety_previous_command_vw=self.last_command.tolist(),live_depth_and_braking_gate=True,
            precision_control_active=False,local_control_margin_m=margin,
            final_command_gate=dict(passed=bool(passed),actual_command_vw=command.tolist(),model=model,margin_m=margin),
            checked_command_horizon_s=self.config['execution']['command_lease_s']+1./self.config['execution']['control_hz'],
            practical_requested_before_gate_vw=original.tolist(),forward_only_route=not reverse_authorized,
            bounded_startup_reverse_authorized=reverse_authorized,
            benchmark_endpoint_used_for_control=False,arrival_geometry_source='practical_current_view_and_safe_stop')
        result=CurvatureNavigator.output(self,command,reason,info,failure=failure,terminal=terminal)
        self.command_issued_at=self.time_s
        result['command_lease']=dict(epoch=self.command_epoch,observation_time_s=float(self.time_s),
            valid_for_s=float(self.config['execution']['command_lease_s']),command_vw=command.tolist())
        return result
