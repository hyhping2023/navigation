"""Explicit depth-v2 selection, retaining existing causal RGB-D task policy."""
from femto_dev.stage2_nav3d import Nav3DPolicy
from .legacy_adapter import DepthV2Checker
from .plane_navigation import TwoPlaneChecker
from . import REVISION
import numpy as np
from time import perf_counter
from femto_dev.stage2_docking3d import DockingCandidates


class _RecordedDockingCandidates(DockingCandidates):
    """Count real control queries without caching or changing their results."""
    def __init__(self,config):
        super().__init__(config);self.assessment_generation=0

    def assess(self,tracker,checker,pose):
        result=super().assess(tracker,checker,pose)
        self.assessment_generation+=1
        return result


class DepthV2Policy(Nav3DPolicy):
    def __init__(self,config,category,detector=None,peek_side=0):
        settings=config['development']['stage2_navigation'].get('depth_v2')
        if not settings or settings.get('implementation_revision')!=REVISION:
            raise ValueError('Explicit depth-v2 configuration required')
        super().__init__(config,category,detector,peek_side)
        self.packet_assessment_reuse=bool(settings.get('reuse_decision_goal_assessment_for_packet',False))
        self.recover_forward_capture=bool(settings.get('recover_forward_capture_after_completed_entry',False))
        self.packet_assessment_generation=None;self.packet_assessment_reused=False
        if self.packet_assessment_reuse:self.docking_candidates=_RecordedDockingCandidates(config)
        if settings['backend_mode']=='full_height_single_map':
            from .full_height_map import FullHeightChecker
            self.checker=FullHeightChecker(self.grid,settings)
        else:
            self.checker=(TwoPlaneChecker(self.grid,settings) if settings['backend_mode']=='two_plane'
                          else DepthV2Checker(self.grid,settings))
        from .startup_handoff import ForwardViewHandoff
        self.forward_handoff=(ForwardViewHandoff(settings['startup_handoff'])
                              if settings.get('startup_handoff',{}).get('enabled',False) else None)
        from .startup_handoff import BoundedStartupScan
        self.bounded_scan=(BoundedStartupScan(settings['startup_handoff'])
                           if settings.get('startup_handoff',{}).get('mode')=='bounded_semantic_scan' else None)
        from .departure_baseline import DepartureBaseline
        baseline=settings.get('departure_baseline',{})
        self.departure_baseline=DepartureBaseline(baseline) if baseline.get('enabled',False) else None
        self.departure_baseline_armed=False
        from .directional_hold import DirectionalEvidenceHold
        hold=settings.get('directional_evidence_hold',{})
        self.directional_hold=DirectionalEvidenceHold(hold) if hold.get('enabled',False) else None
        from .target_acquisition import TargetAcquisition
        acquisition=settings.get('target_acquisition',{})
        self.target_acquisition=TargetAcquisition(acquisition) if acquisition.get('enabled',False) else None
        self.base_semantic_period_s=config['perception']['period_s']
        from .entry_goal import EntryGoalCommit
        entry=settings.get('entry_goal_commit',{})
        self.entry_commit=EntryGoalCommit(entry) if entry.get('enabled',False) else None
        from .continuous_transit import ContinuousTransit
        transit=settings.get('continuous_transit',{})
        if transit.get('enabled',False) and settings['backend_mode'] not in ('two_plane','full_height_single_map'):
            raise ValueError('Continuous transit requires an explicit projected-map candidate')
        self.continuous_transit=ContinuousTransit(transit) if transit.get('enabled',False) else None
        from .staged_approach import StagedApproach
        staged=settings.get('staged_approach',{})
        self.staged_approach=StagedApproach(staged) if staged.get('enabled',False) else None
        self.sink_precision=staged.get('close_precision',{})
        self.handover_survey=None
        self._configure_task_precision()
        if self.departure_baseline is not None and self.checker.body.radius+baseline['maximum_center_radius_m']+.005>.5:
            raise ValueError('Baseline plus the entire expanded turning body must fit the fixed certificate')
        if settings['backend_mode'] in ('layered_search','full','two_plane','full_height_single_map'):
            from .planner_adapter import RoutePlannerAdapter
            self.body_planner=RoutePlannerAdapter(config)
            self.body_planner.start_motion_predicate=self._start_motion_view_supported

    def _reset_navigation(self):
        super()._reset_navigation()
        self._configure_task_precision()
        self.forward_capture_reference=None
        if getattr(self,'entry_commit',None) is not None:self.entry_commit.reset('new_task')
        if getattr(self,'continuous_transit',None) is not None:self.continuous_transit.reset('new_task')
        if getattr(self,'staged_approach',None) is not None:self.staged_approach.reset()
        self.handover_survey=None

    def _configure_task_precision(self):
        p=getattr(self,'sink_precision',{})
        if not p.get('enabled',False):return
        self.close=dict(self.config['development']['close_approach'])
        if self.category in p['categories']:
            self.close.update(lateral_tolerance_m=p['lateral_tolerance_m'],yaw_tolerance_rad=p['yaw_tolerance_rad'])
        departure=self.settings.get('depth_v2',{}).get('staged_approach',{}).get('source_departure',{})
        required=departure.get('enabled',False) and getattr(self,'followup_goal_category',None) is not None
        self.target.minimum_standoff_m=departure['front_standoff_m'] if required else None
        self.target.departure_turn_settings=departure.get('turn_reserve') if required else None
        if required:self.close['longitudinal_tolerance_m']=departure['longitudinal_tolerance_m']

    def set_followup_goal(self,category):
        departure=self.settings.get('depth_v2',{}).get('staged_approach',{}).get('source_departure',{})
        if not departure.get('enabled',False):return
        if category is not None and category not in self.config['categories']:
            raise ValueError('Followup intent must be a commanded semantic category')
        self.followup_goal_category=category
        self._configure_task_precision()

    def set_goal(self,category):
        previous=self.category
        super().set_goal(category)
        self.set_followup_goal(None)
        survey=self.settings.get('depth_v2',{}).get('staged_approach',{}).get('handover_survey',{})
        if (survey.get('enabled',False) and previous in survey['from_categories'] and category in survey['categories']):
            from .handover_survey import HandoverSurvey
            self.handover_survey=HandoverSurvey(survey)

    def _target_approach_goal(self,pose,goal):
        commit=getattr(self,'entry_commit',None)
        if commit is None or self.category not in commit.settings['categories']:
            return self._live_target_approach_goal(pose,goal)
        if self.approach_corridor_prepared:
            commit.reset('entry_prepared_use_live_docking_pose')
            return self._live_target_approach_goal(pose,goal)
        frame=self.native_frame
        chosen=commit.choose(goal,frame.time_s,frame.sequence,self.odometry.anchor_id,self.odometry.source_pose,
            self.settings['target_approach_corridor']['entry_distance_m'],
            lambda q:len(self.checker.assess(q,refine=False)['occupied_xyz'])>0)
        selected,prepared=self._live_target_approach_goal(pose,chosen)
        if prepared:
            commit.reset('entry_completed_revalidate_live_docking_pose')
            # The original geometric handover and forward-capture conditions
            # decide readiness for the current docking pose, without a latch.
            return self._live_target_approach_goal(pose,goal)
        return selected,False

    def _live_target_approach_goal(self,pose,goal):
        selected,prepared=super()._target_approach_goal(pose,goal)
        if not getattr(self,'recover_forward_capture',False):return selected,prepared
        if prepared:
            self.forward_capture_reference=(self.odometry.anchor_id,np.asarray(goal).copy())
            return selected,prepared
        reference=self.forward_capture_reference
        if reference is None:return selected,prepared
        settings=self.settings['target_approach_corridor'];capture=settings.get('forward_capture',{})
        corrected=self.odometry.source_pose(*reference)
        from .startup_handoff import wrap
        if abs(wrap(goal[2]-corrected[2]))>settings['entry_yaw_rad']:
            self.forward_capture_reference=None;return selected,prepared
        diagnostic=self.approach_corridor_diagnostics
        if (settings['enabled'] and capture.get('enabled',False) and
                capture.get('allow_after_completed_entry_heading',False) and diagnostic is not None and
                diagnostic['along_m']>=capture['minimum_along_m'] and
                abs(diagnostic['lateral_m'])<=capture['maximum_lateral_m'] and
                diagnostic['capture_bearing_error_rad']<=capture['maximum_bearing_rad'] and
                diagnostic['yaw_error_rad']<=settings['entry_yaw_rad']):
            # Recover a previously completed entry after a transient target
            # update. This selects the current goal; all path, volume and
            # native braking checks still run with the current observations.
            self.approach_corridor_prepared=True;self.approach_corridor_phase='position'
            diagnostic.update(prepared=True,phase='prepared',forward_capture_candidate=True,
                              recaptured_after_completed_entry=True)
            return np.asarray(goal).copy(),True
        return selected,prepared

    def _startup(self,frame,pose,applied,stopped):
        handoff=self.forward_handoff
        if self.bounded_scan is not None:
            if self.start_prior_anchor is None:self.start_prior_anchor=np.asarray(pose).copy();self.checker.anchor=np.asarray(pose).copy()
            ready=bool(self.target.complete_anchor and self.target.confirmed(frame.time_s))
            goal=self.target.goal() if ready else None
            bearing=None if goal is None else float(np.arctan2(goal[1]-pose[1],goal[0]-pose[0]))
            reference=getattr(self.odometry,'native_reference',None)
            feature_count=0 if reference is None else len(reference[0])
            translation_view_good=self.bounded_scan.observe_translation_quality(pose,frame.sequence,frame.time_s,stopped,feature_count)
            command,status=self.bounded_scan.step(pose,frame.time_s,stopped,ready,bearing)
            scan=self.bounded_scan
            self.panorama.anchor=scan.anchor.copy();self.panorama.started=scan.started
            self.panorama.progress=scan.progress;self.panorama.views=scan.views;self.panorama.failure=scan.failure
            self.status=status
            if scan.failure:self.terminal=True;return np.zeros(2)
            if handoff.observe(frame.sequence,frame.time_s,pose,stopped and scan.allow_handover and translation_view_good,
                    self.coverage.fraction,self.epoch,self.grid.geometry_epoch):
                self.departure_baseline_armed=self.departure_baseline is not None
                self.stage=2;self.status='depth_v2_bounded_scan_handover';return np.zeros(2)
            return command
        if handoff is not None and handoff.observe(frame.sequence,frame.time_s,pose,stopped,
                self.coverage.fraction,self.epoch,self.grid.geometry_epoch):
            self.stage=2;self.status='depth_v2_forward_view_handover'
            return np.zeros(2)
        return super()._startup(frame,pose,applied,stopped)

    def _travel(self,frame,pose,stopped):
        survey=getattr(self,'handover_survey',None)
        if survey is not None:
            override=survey.step(self,frame,pose,stopped)
            if override is not None:return override
        staged=getattr(self,'staged_approach',None)
        if staged is not None:
            override=staged.travel_override(self,frame,pose,stopped)
            if override is not None:return override
        command=self._travel_impl(frame,pose,stopped)
        return staged.guard_transit(self,frame,pose,command) if staged is not None else command

    def _travel_impl(self,frame,pose,stopped):
        acquisition=getattr(self,'target_acquisition',None)
        if acquisition is not None:
            request=self._acquisition_command(frame,pose,stopped)
            if request is not None:return request
        baseline=self.departure_baseline
        if baseline is None or not self.departure_baseline_armed or baseline.done:
            return self._regular_travel(frame,pose,stopped)
        if baseline.started is None:
            remaining=self.settings['views']['total_budget_s']-self.view_total_s
            if self.view_count>=self.settings['views']['maximum_views'] or remaining<baseline.settings['maximum_s']:
                self.status='initial_baseline_observation_budget_unavailable';self.terminal=True;return np.zeros(2)
            self.view_count+=1
        offset=0. if self.bounded_scan is None or self.bounded_scan.departure_offset is None else self.bounded_scan.departure_offset
        refined=False
        if baseline.settings.get('center_guard_mode')=='refine_full_body_certificate':
            from .volume_cover import box_polygon
            from .start_certificate import contains
            refined=all(contains(self.grid.config,
                np.array([[*p,z] for p in box_polygon(box.center,box.size,pose,self.checker.body.margin)
                          for z in self.checker.body.z_bounds(box)]),self.checker.anchor)
                for box in self.checker.body.boxes)
        motion_offset=None if self.bounded_scan is None else self.bounded_scan.baseline_motion_offset
        motion_offset=baseline.settings.get('motion_heading_offset_rad',motion_offset)
        command,status=baseline.step(pose,self.checker.anchor,frame.time_s,frame.sequence,stopped,offset,refined,motion_offset)
        self.status=status
        if baseline.done or baseline.failure:
            if not baseline.accounted:self.view_total_s+=frame.time_s-baseline.started;baseline.accounted=True
            if baseline.failure:self.terminal=True
            return np.zeros(2)
        if command.any() and (not self._start_motion_view_supported(pose,command,.4) or not self._gate(pose,command)):
            self.status='initial_baseline_current_motion_not_certified';return np.zeros(2)
        return command

    def _acquisition_command(self,frame,pose,stopped):
        a=self.target_acquisition;p=a.settings;fix=self.target.fix
        if self.category not in p['categories']:return None
        source_sequence=-1 if fix is None else fix['sequence']
        confirmed=bool(self.target.complete_anchor)
        if a.active is None and (not confirmed and fix is not None and not fix.get('cropped',False) and
                0<=frame.time_s-fix['time_s']<=1. and source_sequence>a.consumed and
                frame.time_s>=a.next_attempt_s and a.attempts<p['maximum_attempts'] and
                self.view_count<self.settings['views']['maximum_views'] and
                self.settings['views']['total_budget_s']-self.view_total_s>=p['maximum_s']):
            # Cancel the old observation task before starting a counted one.
            if self.view is not None:
                self.view_total_s+=max(0.,frame.time_s-self.view['started']);self.view=None
                self._resume_support_advance_clock(frame)
            if self.semantic_search_state is not None:
                state=self.semantic_search_state
                if state['mode'] in ('turn','hold','advance_heading'):
                    self.view_total_s+=max(0.,frame.time_s-state['started'])
                self.semantic_search_state=None
            if self.settings['views']['total_budget_s']-self.view_total_s<p['maximum_s']:return None
            hints=self.target_bearings.recent(frame.time_s)
            from rgbdnav.planning import wrap
            error=0. if not hints else float(np.clip(
                wrap(self.target_bearings.current_yaw(hints[-1])-pose[2]),-p['maximum_turn_rad'],p['maximum_turn_rad']))
            a.begin(frame.time_s,pose,source_sequence,self.odometry.anchor_id,float(pose[2]+error))
            self.view_count+=1;self.route=None;self.pending_observation=None
        if a.active is None:return None
        reference=self.odometry.source_pose(a.active['anchor_id'],a.active['pose'])
        command=a.command(frame.time_s,pose,stopped,reference,confirmed,source_sequence)
        if a.active is None:
            self.view_total_s+=a.finished_elapsed;self.route=None
        if command is None:return None
        self.status='depth_v2_'+a.last['status']
        if command.any() and (not self._start_motion_view_supported(pose,command,.4) or not self._gate(pose,command)):
            self.status='depth_v2_acquisition_current_turn_rejected';return np.zeros(2)
        return command

    def _regular_travel(self,frame,pose,stopped):
        commit=getattr(self,'entry_commit',None)
        if commit is not None and not self.target.complete_anchor:commit.reset('target_unconfirmed')
        hold=getattr(self,'directional_hold',None)
        if hold is not None and hold.active:
            complete=hold.observe(pose,frame.time_s,frame.sequence,stopped,self.grid.geometry_epoch)
            self.status='depth_v2_directional_measured_hold'
            if complete:
                self.view_total_s+=frame.time_s-hold.started
                if hold.failure:self.status=hold.failure;self.terminal=True
                else:
                    hold.remember(pose,self.odometry.anchor_id)
                    self.status='depth_v2_directional_observation_complete'
            return np.zeros(2)
        transit=getattr(self,'continuous_transit',None)
        command=self._continuous_travel(frame,pose,stopped) if transit is not None else None
        if command is None:
            command=super()._travel(frame,pose,stopped)
            if (transit is not None and self.stage==2 and not self.terminal and np.any(command) and self.route is not None and
                    self.view is None and self.pending_observation is None and self.preemptive_stop is None and
                    self.route.get('map_revision')==self.grid.revision):
                role=self.action_audit.get('planning_goal_role')
                if transit.begin(self.route,pose,self.route_goal,role,self._transit_live_goal(),
                        frame.time_s,frame.sequence,self.grid.geometry_epoch):
                    proposed=self._continuous_travel(frame,pose,stopped)
                    if proposed is not None:command=proposed
        if hold is None or self.stage!=2 or self.terminal or command[0]<=0:return command
        reference=(None if hold.reference_pose is None else
            self.odometry.source_pose(hold.reference_anchor,hold.reference_pose))
        if hold.needed(pose,reference):
            views=self.settings['views']
            if self.view_count>=views['maximum_views'] or views['total_budget_s']-self.view_total_s<hold.settings['maximum_s']:
                self.status='directional_observation_budget_exhausted';self.terminal=True;return np.zeros(2)
            self.view_count+=1;hold.begin(pose,frame.time_s,self.grid.geometry_epoch)
            hold.observe(pose,frame.time_s,frame.sequence,stopped,self.grid.geometry_epoch)
            self.status='depth_v2_brake_for_directional_observation';return np.zeros(2)
        hold.remember(pose,self.odometry.anchor_id)
        return command

    def _transit_live_goal(self):
        if (not self.target.complete_anchor or self.target.fix is None or
                not 0<=self.native_frame.time_s-self.target.fix['time_s']<self.settings['docking']['target_memory_s']):
            return None
        return self.target.goal()

    def _continuous_travel(self,frame,pose,stopped):
        transit=self.continuous_transit
        if transit.active is None:return None
        live_goal=self._transit_live_goal()
        if not transit.context_valid(frame.time_s,self.grid.geometry_epoch,live_goal):
            self.route=None
            return None
        a=transit.active
        if (self.view is not None or self.pending_observation is not None or self.preemptive_stop is not None or
                a['role'] in ('target_approach','target_pending_evidence_approach') and live_goal is not None and
                np.linalg.norm(live_goal[:2]-pose[:2])<=self.close['approach_handover_m']):
            transit.reset('task_handover_requires_current_assessment')
            self.route=None
            return None
        if self.last_progress_pose is None or np.linalg.norm(pose[:2]-self.last_progress_pose[:2])>=.05:
            self.last_progress_pose=np.asarray(pose).copy();self.last_progress_s=frame.time_s
        if self.last_progress_s is not None and frame.time_s-self.last_progress_s>self.settings['no_translation_timeout_s']:
            transit.reset('no_translation_progress');self.route=None
            return None
        def certify(command):
            return self._start_motion_view_supported(pose,command,.4) and self._gate(pose,command)
        command=transit.command(pose,frame.time_s,frame.sequence,stopped,certify)
        if command is None:
            self.route=None
            return None
        if transit.active is None:
            self.route=None
        elif transit.active['phase']=='hold' and not transit.active.get('semantic_requested',False):
            # Request an actual new image at the stopped checkpoint. This
            # changes scheduling only; old detections never receive new times.
            self.last_detection_s=-float('inf')
            transit.active['semantic_requested']=True
        self.status='depth_v2_transit_'+transit.last['status']
        self.action_audit=dict(self.action_audit,route_certified=False,
            planning_goal_role=a['role'],planning_goal_se2=a['checkpoint'].tolist(),
            planning_goal_route_certified=False,route_map_revision=a['route_map_revision'],
            guidance_from_committed_route=True,current_motion_recertified=bool(command.any()))
        return command

    def _native_alignment_limits(self):
        return bool(self.stage==3 and isinstance(self.checker,TwoPlaneChecker) and
            self.settings.get('depth_v2',{}).get('align_with_native_stage_limits',False))

    def _gate_actions(self,pose,goal,speed,rate):
        if self._native_alignment_limits():
            speed=min(speed,.03);rate=float(np.clip(rate,-.2,.2))
        # Generate and certify candidates at the actual stage-three limits.
        return super()._gate_actions(pose,goal,speed,rate)

    def _precision(self,pose,goal):
        p=getattr(self,'sink_precision',{})
        if not p.get('enabled',False) or self.category not in p['categories']:
            return super()._precision(pose,goal)
        refinement=self.settings.get('depth_v2',{}).get('staged_approach',{}).get('refined_target_approach',{}) if hasattr(self,'settings') else {}
        refined=refinement.get('enabled',False) and self.category in refinement['categories']
        heading_limit=refinement['maximum_heading_offset_rad'] if refined else p['maximum_heading_offset_rad']
        forward_error=refinement['forward_heading_error_rad'] if refined else .30
        lookahead=refinement['minimum_steering_lookahead_m'] if refined else .12
        import math
        from rgbdnav.planning import wrap
        f=np.array([math.cos(goal[2]),math.sin(goal[2])]);left=np.array([-f[1],f[0]])
        delta=goal[:2]-pose[:2];along=float(delta@f);lateral=float(delta@left)
        done=abs(along)<=self.close['longitudinal_tolerance_m'] and abs(lateral)<=self.close['lateral_tolerance_m']
        entry=getattr(getattr(self,'staged_approach',None),'precision_entry',None)
        normal_entry=(entry is not None and entry.phase=='ready' and self.category in entry.settings['categories'])
        # Once centred and aligned in the outward room, avoid introducing a
        # fresh diagonal heading inside the unchanged lateral tolerance.
        offset=0. if done or normal_entry and abs(lateral)<=self.close['lateral_tolerance_m'] else float(np.clip(math.atan2(lateral,max(along,lookahead)),
            -heading_limit,heading_limit))
        error=wrap(goal[2]+offset-pose[2])
        rate=0. if abs(error)<self.close['heading_deadband_rad'] else float(np.clip(
            1.5*error,-self.close['heading_rate_limit_rad_s'],self.close['heading_rate_limit_rad_s']))
        speed=0. if done or along<.008 or abs(error)>forward_error else min(self.close['precision_speed_m_s'],along*.5)
        return self._gate_actions(pose,goal,speed,rate)

    def _align(self,frame,pose,stopped):
        staged=getattr(self,'staged_approach',None)
        command=(staged.align(self,frame,pose,stopped) if staged is not None else
                 super()._align(frame,pose,stopped))
        if not self._native_alignment_limits() or not np.any(command):return command
        # Reobservation turns can bypass _gate_actions in the inherited close
        # controller. Bound them too, then certify the exact changed command.
        command=np.asarray(command,float).copy()
        command[0]=min(command[0],.03);command[1]=np.clip(command[1],-.2,.2)
        if not self._gate(pose,command):
            self.status='depth_v2_alignment_current_motion_not_certified';return np.zeros(2)
        return command

    def _lease_safe(self,pose,applied,command):
        if not isinstance(self.checker,(DepthV2Checker,TwoPlaneChecker)) or self.checker.mode in ('off','shadow'):
            return super()._lease_safe(pose,applied,command)
        command=np.asarray(command,float)
        from femto_dev.stage2_motion_limits import stage2_linear_limit
        linear_limit=0. if self.stage==1 else .03 if self.stage==3 else stage2_linear_limit(getattr(self,'settings',{}))
        angular_limit=.6 if self.stage==1 else .2 if self.stage==3 else .4
        if command.shape!=(2,) or not 0<=command[0]<=linear_limit or abs(command[1])>angular_limit:return False
        if isinstance(self.checker,TwoPlaneChecker):
            self.checker.startup_rotation=self.stage==1
        return self.checker.certify_native_lease(pose,applied,command)

    def _packet_goal_assessment(self,tracked):
        if (self.packet_assessment_reuse and tracked and self.packet_assessment_generation is not None and
                self.docking_candidates.assessment_generation>self.packet_assessment_generation):
            # Report the assessment used for this frame's decision, including
            # any connected-goal selection. This is not a cached input to a
            # controller or a motion certificate. Every control query and
            # final native lease still executes through the original gates.
            self.packet_assessment_reused=True
            return self.goal_assessment
        return super()._packet_goal_assessment(tracked)

    def _gate(self,pose,command,duration=.4):
        if not isinstance(self.checker,(DepthV2Checker,TwoPlaneChecker)) or self.checker.mode in ('off','shadow'):
            return super()._gate(pose,command,duration)
        command=np.asarray(command,float)
        from femto_dev.stage2_motion_limits import stage2_linear_limit
        limit=stage2_linear_limit(getattr(self,'settings',{})) if self.stage==2 else .12
        if (command.shape!=(2,) or not np.isfinite(command).all() or not command.any() or
                command[0]<0 or command[0]>limit or abs(command[1])>.4):return False
        if isinstance(self.checker,TwoPlaneChecker):
            self.checker.startup_rotation=self.stage==1
        if (not self.checker.motion(pose,command,duration) or
                not self.checker.certify_native_lease(pose,self.current_applied,command)):
            self.blocker=self.checker.diagnostic();return False
        return True

    def _measured_probe_free(self,probes):
        if isinstance(self.checker,TwoPlaneChecker):
            return self.grid.evidence_summary(probes)['free']
        return super()._measured_probe_free(probes)

    def step_native(self,frame,applied_vw=(0.,0.)):
        began=perf_counter()
        acquisition=getattr(self,'target_acquisition',None)
        transit=getattr(self,'continuous_transit',None)
        if transit is not None:
            self.config['perception']['period_s']=self.base_semantic_period_s
            if transit.active is not None and transit.active['phase']!='hold':
                live=self.target.goal() if self.target.complete_anchor else None
                near=live is not None and np.linalg.norm(live[:2]-self.grid.current_pose[:2])<=.35
                if not near:self.config['perception']['period_s']=transit.settings['transit_semantic_period_s']
        if acquisition is not None:
            self.config['perception']['period_s']=(acquisition.settings['semantic_period_s']
                if acquisition.active is not None else self.base_semantic_period_s)
        self.packet_assessment_reused=False
        self.packet_assessment_generation=(self.docking_candidates.assessment_generation
                                          if self.packet_assessment_reuse else None)
        packet=super().step_native(frame,applied_vw)
        if self.sink_precision.get('enabled',False):
            packet['heading_tolerance_rad']=self.close['yaw_tolerance_rad']
            packet['desired_front_standoff_m']=(getattr(self.target,'minimum_standoff_m',None) or
                self.config['development']['station_standoff_from_measured_surface_m'][self.category])
        if transit is not None:
            if (packet['stage']!=2 or packet['terminal'] or not packet['tracking']['tracked'] or
                    packet['status'] in ('nav3d_geometry_changed_brake_and_revalidate',
                        'nav3d_brake_before_current_frame_localization_gap','nav3d_native_lease_not_certified',
                        'nav3d_current_support_measurement_required','nav3d_certified_current_support_heading_recovery')):
                transit.reset('interrupted_'+packet['status'])
        phase=perf_counter()
        if self.checker.optimization.get('sync_index_every_frame',True):self.checker.sync()
        packet['depth_v2']=self.checker.stats()
        packet['depth_v2']['implementation_revision']=REVISION
        survey=getattr(self,'handover_survey',None)
        if survey is not None:packet['depth_v2']['handover_survey']=dict(survey.last,done=survey.done)
        if transit is not None:packet['depth_v2']['continuous_transit']=dict(transit.last)
        staged=getattr(self,'staged_approach',None)
        if staged is not None:packet['depth_v2']['staged_approach']=dict(staged.last)
        if self.settings.get('depth_v2',{}).get('staged_approach',{}).get('source_departure',{}).get('enabled',False):
            packet['depth_v2']['task_intent']=dict(next_category=getattr(self,'followup_goal_category',None),
                minimum_standoff_m=getattr(self.target,'minimum_standoff_m',None),
                longitudinal_tolerance_m=self.close['longitudinal_tolerance_m'],
                heading_tolerance_rad=self.close['yaw_tolerance_rad'],motion_authority=False)
        extent=getattr(self.target.current_support,'extent',None)
        if extent is not None:packet['depth_v2']['close_view_extent']=dict(extent.last)
        if acquisition is not None:
            packet['depth_v2']['target_acquisition']=dict(acquisition.last,active=acquisition.active is not None)
        commit=getattr(self,'entry_commit',None)
        if commit is not None:packet['depth_v2']['entry_goal_commit']=dict(commit.last)
        staged=getattr(self,'staged_approach',None)
        reference=None if staged is None else getattr(staged,'precision_reference',None)
        if reference is not None:packet['depth_v2']['precision_goal_reference']=dict(reference.last)
        packet['depth_v2']['strict_native_navigation_accepted']=False
        if isinstance(self.checker,TwoPlaneChecker):
            packet.update(route_projection_authorizes_motion=True,
                          motion_geometry_contract='nominal_two_planes_with_two_body_footprints',
                          full_height_3d_certification=False)
            if self.settings.get('task_goal_reporting',False):
                from .task_goal import task_goal_summary
                packet['measured_target']=(None if self.target.fix is None else
                    {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in self.target.fix.items()})
                measured_goal=self.target.goal()
                packet['measured_goal_se2']=None if measured_goal is None else measured_goal.tolist()
                packet['task_navigation']=task_goal_summary(packet,self.settings['docking']['target_memory_s'])
        if self.packet_assessment_reuse:
            packet['depth_v2']['packet_goal_assessment']=dict(
                reused_current_decision=self.packet_assessment_reused,
                assessment_map_revision=packet['docking_candidate_assessment'].get('map_revision'),
                cross_frame_reuse=False,motion_authority=False)
        if getattr(self.checker,'mode',None)=='full_height_single_map':
            packet.update(motion_geometry_contract='nominal_full_height_single_cuboid_projection',
                full_height_3d_certification=not self.grid.ray_rule,measurement_uncertainty_certified=False,
                free_evidence_rule=self.grid.settings['free_rule'])
        if self.forward_handoff is not None:
            packet['depth_v2']['startup_handoff']=self.forward_handoff.last.copy()
            if self.bounded_scan is not None:
                packet['depth_v2']['startup_handoff'].update(scan_phase=self.bounded_scan.phase,
                    best_translation_view=self.bounded_scan.best_translation_view,
                    retargeted_weak_handover=self.bounded_scan.retargeted_weak_handover,
                    baseline_motion_offset_rad=self.bounded_scan.baseline_motion_offset)
        if self.departure_baseline is not None:
            baseline=self.departure_baseline
            if packet['terminal'] and baseline.started is not None and not baseline.accounted:
                self.view_total_s+=frame.time_s-baseline.started;baseline.accounted=True
                packet['stage2_observation_elapsed_s']=self.view_total_s
            packet['depth_v2']['departure_baseline']=baseline.last.copy()
        if self.directional_hold is not None:
            hold=self.directional_hold
            if packet['terminal'] and hold.active:
                self.view_total_s+=frame.time_s-hold.started;hold.active=False
                packet['stage2_observation_elapsed_s']=self.view_total_s
            packet['depth_v2']['directional_evidence_hold']=hold.last.copy()
        if self.checker.v2.get('compact_volume_proof_telemetry',False):
            from .telemetry import compact_volume_proofs
            packet=compact_volume_proofs(packet)
            packet['depth_v2']['proof_telemetry']=dict(successful_nested_proofs_compacted=True,
                authority_unchanged=True,raw_causal_replay_inputs_retained=True)
        packet['depth_v2']['wall_time_source']='policy_ingress_in_synchronous_native_runner_not_hardware_capture'
        packet['computation_timings_s']['v2_final_index_sync_s']=perf_counter()-phase
        packet['computation_timings_s']['total_s']=perf_counter()-began
        packet['decision_wall_monotonic_s']=perf_counter()
        return packet

