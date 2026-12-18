"""Joint entry/final approach and independently measured target-height docking."""
import math
import numpy as np
from .v74_navigator import V74Navigator
from .v72_navigator import copy_front
from .metric_front import SOURCE
from .paired_approach import paired_route
from .docking_region import axis_region_candidates
from .curvature_map import ArcChecker
from .clearance_recovery import RecoveryChecker as KnownSpaceChecker
from .depth_safety import reachable_prefix,clearance_escape,command_horizon
from .laser_front import laser_pose_quality
from .object_front import front_errors
from .waypoint_navigator import wrap
from .station_confirmation import StationConfirmation


class V75Navigator(V74Navigator):
    def reset(self):
        super().reset();self.metric_installed=False;self.metric_installs=0
        self.metric_confirmation=None;self.paired_routes=0;self.final_gate_rejections=0
        self.last_paired_plan_info=None
        self.station_geometry=None;self.station_geometry_sequence_start=None
        self.station_geometry_processed_stamp=None;self.station_geometry_raw_checks=[]
        self.station_geometry_committed=False
        self.paired_capture_checks_deferred=0

    def step(self,grid,geometry,target,time_s):
        self.update_actuator_velocity(time_s)
        return super().step(grid,geometry,target,time_s)

    def update_axis(self,target,time_s):
        if self.metric_installed:
            measured=target.front_pose(time_s,provisional=True)
            if measured is None or measured.get('source')!=SOURCE:return
        super().update_axis(target,time_s)
        if self.axis_anchor is not None and self.axis_anchor.get('source')==SOURCE:
            target.metric_memory.capture_certificate(self.axis_anchor)

    def metric_snapshot(self,target):
        front=self.metric_confirmation or self.axis_anchor
        if front is not None and front.get('source')==SOURCE:
            saved=target.metric_memory.certificate_snapshot(front.get('metric_certificate_id'))
            if saved:return saved
        return target.metric_memory.snapshot()

    def prepare_support_front(self,grid,pose,target,hint,t,geometry=None):
        measured=target.front_pose(t,provisional=True)
        if measured is None or measured.get('source')!=SOURCE:
            if not self.metric_installed:return super().prepare_support_front(grid,pose,target,hint,t,geometry=geometry)
            return
        self.boundary_front=self.boundary_selection=None
        if not self.metric_installed:
            self.metric_installed=True;self.metric_installs+=1
            self.axis_anchor=copy_front(measured);self.axis_first_seen=t;self.axis_last_update=None
            self.goal=self.plan_start=self.docking_station=None
            self.parking_front=self.parking_geometry_anchor=self.parking_anchor=None
            self.region_captured=self.parking=False;self.station_phase='travel'
            self.path_se2=np.empty((0,3));self.path=self.path_se2[:,:2];self.controller.reset()
            # A prior escape is a separate route transaction. Retain its
            # attempt budget, but discard that route when metric staging owns
            # navigation; the ordinary final command gate still checks braking.
            self.clearance_recovery.active=False
            self.clearance_recovery.stage='superseded_by_metric_staging'
            self.planning_trigger='measured_RGB_facade_replaces_single_height_hypothesis'
            self.route_brake_until=t+max(abs(self.safety_velocity)/np.array([
                self.config['execution']['linear_acceleration_m_s2'],self.config['execution']['angular_acceleration_rad_s2']]))+.1
            self.approach_progress_center=measured['center_xy'].copy();self.approach_distance_field=None
            self.approach_best_distance=self.approach_best_target_range=math.inf;self.approach_progress_time=t

    def update_terminal_front(self,geometry,target,time_s):
        if not self.metric_installed:return super().update_terminal_front(geometry,target,time_s)
        self.laser_front=None
        front=self.axis_anchor if self.terminal_owned else target.front_pose(time_s,provisional=True)
        if front is None or front.get('source')!=SOURCE or not front.get('geometry_ready'):
            self.metric_confirmation=None;return
        self.metric_confirmation=copy_front(front)
        stamp=max(getattr(target,'visual_last_seen',-1e6),target.last_seen)
        self.metric_confirmation.update(last_seen_s=float(stamp),ready=bool(
            target.confirmed(time_s) and self.precision_quality_good and 0.<=time_s-stamp<.6))
        if self.parking:self.parking_front=copy_front(self.metric_confirmation)

    def verification_front(self,target,time_s):
        if self.metric_installed:
            return self.metric_confirmation if self.metric_confirmation is not None and self.metric_confirmation['ready'] else None
        return super().verification_front(target,time_s)

    def tracking_front(self,geometry,time_s):
        if not self.metric_installed:return self.laser_front
        front=self.metric_confirmation
        if front is None or not front.get('geometry_ready'):return None
        return dict(front,metric_pose_good=laser_pose_quality(geometry,time_s,self.docking),
            metric_pose_check_time_s=float(time_s))

    def command_checker(self,grid):
        if self.metric_installed:return KnownSpaceChecker(grid)
        return super().command_checker(grid)

    def parking_turn_clear(self,grid,pose,heading,*,reserve=True):
        if not self.metric_installed:return super().parking_turn_clear(grid,pose,heading,reserve=reserve)
        checker=KnownSpaceChecker(grid);margin=checker.margin
        if reserve and not self.primary_inspection_only and self.view_goals_override is None:
            margin+=self.h['parking_reserve_m']+max(.03,self.forward['parking_position_tolerance_m'])
        delta=wrap(heading-pose[2]);wiggle=self.config['waypoints']['recheck_heading_reserve_rad']
        lo,hi=min(-wiggle,delta-wiggle),max(wiggle,delta+wiggle)
        poses=np.tile(pose,(max(2,int(math.ceil((hi-lo)/.03))+1),1)).astype(float)
        poses[:,2]+=np.linspace(lo,hi,len(poses))
        return bool(checker.batch_poses(poses,margin=margin,require_known=True).all())

    def inspection_goals(self,grid,pose,target,t):
        old=super().inspection_goals(grid,pose,target,t)
        front=target.front_pose(t,provisional=True)
        if front is None:return old
        center=front['center_xy'];normal=front['normal_xy'];tangent=np.array([-normal[1],normal[0]])
        goals=[];checker=KnownSpaceChecker(grid)
        for distance in (1.,1.2,1.4,1.6):
            for lateral in (0.,-.12,.12):
                xy=center+distance*normal+lateral*tangent
                if not .12<=np.linalg.norm(xy-pose[:2])<=2.5:continue
                heading=math.atan2(center[1]-xy[1],center[0]-xy[0]);q=np.r_[xy,heading]
                if checker.batch_poses([q],require_known=True).all():
                    goals.append(np.r_[q,4*abs(lateral)+abs(distance-1.2)*.3])
        if not goals:return old
        # Prefer a full frontal view before entering the close clipped view.
        if len(old):old=old.copy();old[:,3]+=1.
        return np.vstack((np.asarray(goals),old))

    def candidate_goals(self,grid,pose,target,t):
        if self.view_goals_override is not None:return super().candidate_goals(grid,pose,target,t)
        if self.metric_installed:
            front=target.front_pose(t,provisional=True)
            if front is None:return np.empty((0,4)),False
            self.primary_inspection_only=not front.get('geometry_ready',False)
            if self.primary_inspection_only:return self.inspection_goals(grid,pose,target,t),False
            if self.docking_station is not None and self.station_intent_clear(grid,self.docking_station[:3]):
                return self.docking_station[None,:].copy(),True
            goals,rejected=axis_region_candidates(grid,front,self.docking,self.alignment,lambda q:self.station_intent_clear(grid,q))
            self.candidate_rejections=rejected;self.region_candidate_count=len(goals)
            return goals,bool(len(goals) and np.min(np.linalg.norm(goals[:,:2]-pose[:2],axis=1))<=self.h['fine_planning_distance_m'])
        return super().candidate_goals(grid,pose,target,t)

    def direct_axis_route(self,grid,pose,goals):
        if (self.view_goals_override is None and not self.primary_inspection_only
                and self.axis_anchor is not None and self.axis_anchor.get('geometry_ready') and len(goals)):
            result,info=paired_route(grid,pose,self.axis_anchor,goals,
                lambda q,yaw:self.parking_turn_clear(grid,q,yaw),budget_s=self.h['fine_planner_budget_s'])
            self.last_paired_plan_info=info
            if result is not None:
                path,final=result;self.paired_routes+=1
                return path,True,dict(info,planner='paired_entry_and_axis_approach',complete=True,
                    full_sweep_checked=True,canonical_edge_revalidation=True,forward_only_primitives=True,
                    reason='checked_paired_docking_route'),final
        return super().direct_axis_route(grid,pose,goals)

    def record_region_plan(self,selected,complete):
        if not self.metric_installed:return super().record_region_plan(selected,complete)
        if (not complete or selected is None or self.view_goals_override is not None
                or self.primary_inspection_only):return
        front=self.axis_anchor
        self.docking_standoff=float((selected[:2]-front['center_xy'])@front['normal_xy'])
        self.docking_station=np.r_[selected[:2],front['heading_rad'],0.]
        self.station_selection_count+=1

    def try_position_capture(self,grid,pose,target,t):
        # A complete paired plan already owns the entry turn and final axis
        # segment. The legacy region handoff can otherwise discard that plan
        # at its entry, before facing the target, then retain the lateral error
        # during a straight creep. Finish the normal parking follower instead.
        # Its endpoint braking/position test leads to settle/align/observe;
        # all original geometry, command and arrival gates still apply.
        if (self.config.get('docking_transitions',{}).get('finish_paired_route_before_capture')
                and self.parking and self.station_phase=='travel' and self.plan_complete
                and self.plan_info.get('planner')=='paired_entry_and_axis_approach'):
            self.paired_capture_checks_deferred+=1
            return False
        return super().try_position_capture(grid,pose,target,t)

    def arrival_ready(self,target,pose,t,distance,bearing):
        if not self.metric_installed:return super().arrival_ready(target,pose,t,distance,bearing)
        front=self.verification_front(target,t);raw=self.actual_target
        if (front is None or raw is None or not raw.confirmed(t) or not self.precision_quality_good
                or np.max(np.abs(self.safety_velocity))>.005
                or not front.get('center_complete') or front.get('metric_geometry_sources',0)<3
                or not 0.<=t-front['metric_measurement_time_s']<=self.config['metric_front']['memory_s']
                or not self.final_position_ready(target,pose,t,distance)):return False
        # The second fresh observation is already available at this decision.
        # Check its current pose now, then validate the returned command again
        # in output; a valid station need not wait another observation tick.
        if self.config.get('docking_transitions',{}).get('metric_station_geometry_checks'):
            self.record_current_station_geometry()
        checks=[stamp for stamp,n in self.station_checks if n and stamp>=self.observe_started]
        error=front_errors(front,pose,self.docking_standoff)
        if (self.config.get('docking_transitions',{}).get('metric_station_geometry_checks')
                and (self.station_geometry is None or not self.station_geometry.ready(t,front.get('metric_certificate_id')))):
            return False
        return bool(len(set(checks))>=2 and 0.<=t-max(raw.visual_last_seen,raw.last_seen)<.6
            and abs(error['heading_error_rad'])<=self.alignment['heading_tolerance_rad']
            and abs(error['center_bearing_error_rad'])<.07)

    def output(self,command,reason,info,*,failure=None,terminal=False):
        result=super().output(command,reason,info,failure=failure,terminal=terminal)
        state=result['controller_state']
        state.update(metric_facade_installed=self.metric_installed,metric_facade_installs=self.metric_installs,
            paired_complete_routes=self.paired_routes,paired_entry_plan_info=self.last_paired_plan_info,
            paired_capture_checks_deferred=self.paired_capture_checks_deferred)
        if self.metric_installed:
            state.update(precision_control_active=False,local_control_margin_m=self._grid.motion_margin,
                arrival_geometry_source='verified_metric_RGB_facade_and_fresh_SAM',
                metric_front_confirmation=({k:v.tolist() if hasattr(v,'tolist') else v for k,v in self.metric_confirmation.items()}
                    if self.metric_confirmation is not None else None))
        result=self.validate_final_command(result)
        return self.validate_station_observations(result)

    def station_geometry_enabled(self):
        return bool(self.metric_installed and self.station_phase=='observe'
            and self.config.get('docking_transitions',{}).get('metric_station_geometry_checks'))

    def new_station_confirmation(self):
        return StationConfirmation(self.alignment)

    def station_confirmation_front(self,target,time_s):
        return self.verification_front(target,time_s)

    def station_confirmation_identity(self,front):
        return front.get('metric_certificate_id') if front is not None else None

    def record_current_station_geometry(self,*,command=None,velocity=None,failure=None):
        if not self.station_geometry_enabled():return
        if self.station_geometry_sequence_start!=self.observe_started:
            self.station_geometry=self.new_station_confirmation()
            self.station_geometry_sequence_start=self.observe_started
            self.station_geometry_processed_stamp=None;self.station_geometry_committed=False
        ledger=self.station_geometry
        if not self.station_geometry_committed:
            current=[(t,n) for t,n in self.station_checks if t==self.time_s]
            if current and self.station_geometry_processed_stamp!=self.time_s:
                stamp,count=current[-1];raw=self.actual_target
                front=self.station_confirmation_front(raw,self.time_s) if raw is not None else None
                ledger.observe(stamp,front,self._pose,self.docking_standoff,
                    visual_time_s=getattr(raw,'visual_last_seen',-1e6),
                    visual_valid=bool(count and raw is not None and raw.confirmed(stamp) and not failure),
                    pose_good=self.precision_quality_good,
                    velocity=self.safety_velocity if velocity is None else velocity,
                    command=self.last_command if command is None else command)
                self.station_geometry_raw_checks.append(dict(time_s=stamp,semantic_accepted_count=count,
                    observation_sequence_started_s=self.observe_started,**{k:v for k,v in ledger.records[-1].items() if k!='time_s'}))
                self.station_geometry_processed_stamp=stamp
            self.reconcile_station_geometry_checks()

    def reconcile_station_geometry_checks(self):
        accepted={r['time_s'] for r in self.station_geometry.accepted}
        self.station_checks=[(t,n if t in accepted else 0) if t>=self.observe_started else (t,n)
            for t,n in self.station_checks]

    def validate_station_observations(self,result):
        if not self.station_geometry_enabled():return result
        state=result['controller_state']
        self.record_current_station_geometry(command=result['command_vw'],
            velocity=state['safety_previous_velocity_vw'],failure=result.get('failure'))
        ledger=self.station_geometry
        if not self.station_geometry_committed:
            # A check prepared before the decision cannot survive a later
            # moving or rejected command. Preserve that rejected raw record.
            if (ledger.records and ledger.records[-1]['time_s']==self.time_s and ledger.records[-1]['passed']
                    and (np.max(abs(np.asarray(result['command_vw'])))>1e-9
                        or np.max(abs(np.asarray(state['safety_previous_velocity_vw'])))>.005
                        or result.get('failure'))):
                ledger.records[-1].update(passed=False,observation_geometry_passed=True,
                    reason='station_check_followed_by_unverified_motion')
                ledger.accepted=[]
                self.station_geometry_raw_checks[-1].update(ledger.records[-1])
                self.reconcile_station_geometry_checks()
            if result.get('terminal'):
                front=self.station_confirmation_front(self.actual_target,self.time_s)
                valid=bool(front is not None and ledger.ready(self.time_s,self.station_confirmation_identity(front))
                    and not result.get('failure'))
                if not valid:
                    result.update(terminal=False,reason='station_geometry_sequence_unverified')
                    state['reason']=result['reason'];self.terminal=False
                else:self.station_geometry_committed=True
        state.update(station_detection_times_s=[t for t,n in self.station_checks],
            station_detection_counts=[n for t,n in self.station_checks],
            station_geometry_checks_enabled=True,
            station_geometry_raw_checks=list(self.station_geometry_raw_checks),
            station_geometry_accepted_times_s=[r['time_s'] for r in ledger.accepted],
            station_geometry_arrival_committed=self.station_geometry_committed)
        return result

    def validate_final_command(self,result):
        state=result['controller_state']
        # Validate exactly the final command that leaves the inherited output
        # chain. No later clipping can turn an accepted escape into a different
        # unverified motion. Recompute distances from the final map state.
        if self._grid is not None:
            self._grid._distance=None
            previous=np.asarray(state['safety_previous_velocity_vw']);actual=np.asarray(result['command_vw'])
            escape=result['reason'] in ('startup_clearance_escape','search_clearance_escape')
            checker=self.command_checker(self._grid)
            recovery=state.get('recovery_hard_margin_m')
            if recovery is not None:checker=KnownSpaceChecker(self._grid);checker.margin=float(recovery)
            horizon=command_horizon(actual,self.safety)
            valid=(clearance_escape(self._grid,self._pose,actual,previous=previous) if escape
                else reachable_prefix(checker,self._pose,previous,actual,horizon))
            state['final_command_gate']=dict(passed=bool(valid),actual_command_vw=actual.tolist(),
                model='escape_with_braking_and_clearance_progress' if escape else 'acceleration_and_full_braking',
                margin_m=self.safety['escape_hard_margin_m'] if escape else checker.margin)
            if not valid:
                self.final_gate_rejections+=1
                if escape:
                    checker=KnownSpaceChecker(self._grid);checker.margin=self.safety['escape_hard_margin_m']
                    state['recovery_hard_margin_m']=checker.margin
                brake=reachable_prefix(checker,self._pose,previous,[0.,0.],.35)
                result.update(command_vw=[0.,0.],terminal=False,failure='final_command_gate_blocked',
                    reason='final_command_rejected_before_execution')
                state.update(command_braking_checked=True,checked_command_horizon_s=.35,
                    final_gate_braking_checked=bool(brake),final_gate_rejections=self.final_gate_rejections,
                    reason='final_command_rejected_before_execution')
                self.last_command=np.zeros(2);self.terminal=False
                self.exit_failure=('final_command_rejected_before_execution','final_command_gate_blocked')
        return result
