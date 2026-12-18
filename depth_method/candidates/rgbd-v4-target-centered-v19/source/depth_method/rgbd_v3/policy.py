"""V3 navigation state machine, reusing measured RGB-D localization and mapping.

The inherited observation pipeline owns alignment, SLAM, ray integration and
native lease certification. None of the old travel/docking recovery branches
select v3 actions. Exit is a separate, explicitly authorized stage-three mode.
"""
import math
import time
import numpy as np
from femto_dev.stage2_nav3d import Nav3DPolicy
from femto_dev.navigation import FemtoPolicy
from rgbdnav.planning import advance, wrap
from .checker import RetraceChecker
from rgbd_v2.semantic_async import AsyncSemantics, SemanticSource
from .configuration import validate
from .geometry import CircleMap, rotation_radius
from .semantic_map import SemanticAtlas
from .trajectory import DockPlan, PathFollower, entry_curve, path_clear, transit_command, arrival_curve_screen
from .bearing_guidance import BearingGuidance
from .observation import ObservationLoop
from .arrival import assess as assess_arrival, entry_endpoints
from .candidate_inspection import CandidateInspection
from .transit_clearance import ReservedRoutes, margin, path_deviation, reserved_lease, translation_cover
from .return_trace import TravelHistory, select_return, departure_prefix
from .transit_following import ClearanceConnector, speed_cap
from .target_handoff import TargetHandoff
from .staging_search import candidates as staging_candidates, motion_time
from .frontal_handover import FrontalHandover
from .approach_reference import ApproachReference
from .practical_dock import PracticalDock


class CircularNavigationPolicy(ObservationLoop, Nav3DPolicy):
    def __init__(self,config,category,detector=None,peek_side=0):
        self.v3=validate(config)
        self.initialize_observation(config,category)
        self.checker=RetraceChecker(self.grid,self.settings['depth_v2'])
        self.radius=rotation_radius(self.grid.settings['body_bounds_m'],config['robot']['obstacle_margin_m'])
        self.atlas=SemanticAtlas(config['camera'])
        self.semantic_worker=AsyncSemantics(detector) if detector is not None else None
        self.semantic_last_submission=-math.inf;self.semantic_records=[]
        self.semantic_coverage=np.zeros(24,bool)
        self.phase='panorama';self.followup_goal_category=None
        self.circle=None;self.circle_version=None;self.transit_path=None;self.transit_role=None
        self.dock_plan=None;self.follower=None;self.pending_category=None;self.entry_committed=False
        self.entry_replans=0;self.last_plan_attempt=-math.inf;self.last_failure=None
        self.confirm_started=None;self.confirm_sequences=set();self.executed_entry=[]
        self.staging_observe_since=None;self.scan_after_panorama=False
        self.last_moved_pose=None;self.last_moved_s=None
        self.recovery_exit=False;self.recovery_reason=None
        self.selected_standoff=self.v3['entry_standoff_m']
        self.local_staging_reposition=False;self.entry_selection_diagnostic=None
        self.entry_target_assessment=None;self.entry_target_checked_sequence=None
        self.bearing_guide=BearingGuidance(config,self.adapter,self.v3)
        self.bearing_considered_sequence=-1;self.bearing_route_source=None
        self.candidate_inspection=CandidateInspection(self.v3['candidate_inspection'])
        self.reserved_routes=None;self.transit_brake_pending=False
        self.transit_clearance_diagnostic={};self._reserve_cache=None
        self.staging_selection_diagnostic=None
        self.travel_history=TravelHistory();self.return_selection=None;self.transit_connector=None
        self.target_handoff=TargetHandoff(self.v3['target_handoff'])
        self.bearing_selection_diagnostic=None;self.return_completed=None
        self.frontal=FrontalHandover(self.v3['frontal_handover'])
        self.approach_reference=ApproachReference(self.v3['approach_reference'])
        self.entry_stop_diagnostic=None
        self.practical_dock=PracticalDock(self.v3['practical_docking'])

    def set_followup_goal(self,category):
        if category is not None and category not in self.config['categories']:
            raise ValueError('Unknown follow-up target')
        self.followup_goal_category=category

    def set_goal(self,category):
        if not self.terminal or self.status!='arrived_rgbd_confirmed' or self.dock_plan is None:
            raise ValueError('Exit requires a confirmed stopped arrival and retained entry path')
        if category not in self.config['categories']:
            raise ValueError('Unknown next target')
        poses,staging=self.dock_plan.current(self.odometry)
        distance=float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum())
        if distance>self.v3['maximum_exit_distance_m']:
            raise ValueError('Committed exit exceeds registered reverse distance')
        views=[v for v in self.atlas.views if category in v['scores'] and self.grid.time-v['time_s']<=120.]
        heading=None
        if views:
            view=max(views,key=lambda v:float(np.max(v['scores'][category])))
            source=self.odometry.source_pose(view['anchor'],view['pose'])
            heading=float(self.atlas.directions(source[2])[np.argmax(view['scores'][category])])
        plan,self.return_selection=select_return(self.travel_history,self.dock_plan,self.odometry,
            self._refresh_circle(),self.checker,self.v3['earlier_return'],heading)
        self.return_completed=None
        self.reset_goal_observation(category)
        self.dock_plan=plan
        poses,_=plan.current(self.odometry)
        self.pending_category=category;self.phase='exit';self.stage=3;self.terminal=False
        self.recovery_exit=False
        self.follower=PathFollower(poses[::-1],reverse=True)
        self.status='v3_exit_requested';self.zero_since=None;self.confirm_started=None
        # The native owner installs a receiver for this new task epoch now.
        # Movement toward the new target starts only after retracing the exit.

    def _complete_exit(self):
        locked=self.approach_reference
        keep_reference=bool(self.recovery_exit and locked.active and
            self.recovery_reason not in ('locked_reference_confirmed_contradiction','target_reference_changed') and
            locked.category==self.category and locked.epoch==self.epoch and
            0<=self.grid.time-locked.plan.target_time_s<=locked.p['maximum_age_s'])
        if not keep_reference:locked.reset()
        self.frontal.reset()
        self.practical_dock.reset()
        self.frontal.prefer_current_view = bool(self.recovery_exit)
        self.loop_windows.open('completed_retrace_handover')
        self.return_completed=dict(time_s=self.grid.time,pose=self.grid.current_pose.tolist(),
            trajectory_id=getattr(self.dock_plan,'identifier',None),selection=self.return_selection,
            reanchor_diagnostic=getattr(self.dock_plan,'reanchor_diagnostic',None))
        self.return_completed.update(actual_circle_extra_m=margin(self._refresh_circle(),self.grid.current_pose),
            actual_departure_prefix=departure_prefix(self._refresh_circle(),self.grid.current_pose,self.v3['earlier_return']))
        self.stage=2;self.phase='transit';self.pending_category=None;self.dock_plan=None;self.follower=None
        self.transit_path=None;self.transit_role=None;self.followup_goal_category=None;self.entry_committed=False
        self.confirm_started=None;self.confirm_sequences=set()
        if not self.recovery_exit:self.entry_replans=0
        self.executed_entry=[];self.last_moved_pose=None;self.last_moved_s=None
        self.status='v3_exit_complete_next_target';self.semantic_last_submission=-math.inf
        self.recovery_exit=False
        self.selected_standoff=self.v3['entry_standoff_m'];self.local_staging_reposition=False
        self.staging_selection_diagnostic=None
        self.travel_history.clear();self.transit_connector=None
        self.transit_brake_pending=False;self.transit_clearance_diagnostic={}
        if keep_reference:
            # Recover a route to the SAME target; a tracking or occupancy
            # rejection is not evidence that the physical target moved.
            self.frontal.active=True
            self.frontal.reference=locked.plan
            self.frontal.reference_time=locked.plan.target_time_s
            self.frontal.reference_sources=[dict(s) for s in locked.sources]
            self.frontal.last['retained_after_same_goal_recovery']=True
            self.frontal._state(self,'select')

    def _request_entry_recovery(self,reason):
        if self.entry_replans>=self.v3['maximum_entry_replans']:
            self.terminal=True;self.status='v3_entry_replan_budget_exhausted';return
        self.recovery_reason=reason;self.phase='recovery_brake'
        self.status='v3_brake_before_entry_recovery'

    def _start_recovery_exit(self,pose,poses,staging):
        nearest=int(np.argmin(np.linalg.norm(poses[:,:2]-pose[:2],axis=1)))
        prefix=np.vstack((poses[:nearest+1],pose))
        self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,staging,prefix,
                                    self.dock_plan.target_sequence,self.dock_plan.target_time_s)
        self.pending_category=self.category;self.recovery_exit=True;self.entry_replans+=1
        self.follower=PathFollower(prefix[::-1],reverse=True)
        self.phase='exit';self.zero_since=None

    def update_semantics(self,frame,pose):
        worker=self.semantic_worker
        if worker is None:return
        for result in worker.poll():
            source=result['source'];age=frame.time_s-source.frame.time_s
            accepted=(result.get('error') is None and 0<=age<=self.v3['semantic_max_source_age_s'])
            record=dict(sequence=source.frame.sequence,source_time_s=source.frame.time_s,age_s=age,
                        accepted=accepted,error=result.get('error'))
            if accepted:
                self.atlas.observe(source,result.get('relevance_scores',{}))
                if source.task_epoch==self.epoch and source.category==self.category:
                    self.bearing_guide.observe(source,result['detections'])
                    corrected=self.odometry.source_pose(source.anchor,np.asarray(source.odom_pose))
                    self.target.identity_landmarks=(source.frame.sequence,source.frame.time_s,result.get('identity_landmarks',[]))
                    self.target.current_support.now=frame.time_s;self.target.current_support.budget=self.grid.pose_budget
                    self.target.update_native(source.frame,corrected,result['detections'])
                else:record['target_rejected_reason']='different_task_epoch_or_category'
            self.semantic_records.append(record)
        self.semantic_records=self.semantic_records[-24:]
        self.semantic_coverage=self.atlas.coverage(self.odometry,self.category)
        if frame.time_s-self.semantic_last_submission>=self.v3['semantic_period_s']-1e-8:
            # Native capture already owns immutable frame arrays for this call.
            # Store the exact original frame/pose, never substitute a later RGB.
            worker.submit(SemanticSource(frame,self.odometry.anchor_id,tuple(pose),self.category,self.epoch))
            self.semantic_last_submission=frame.time_s

    def _startup(self,frame,pose,applied,stopped):
        if self.start_prior_anchor is None:
            self.start_prior_anchor=pose.copy();self.checker.anchor=pose.copy()
        if not self.scan_after_panorama:
            command=FemtoPolicy._startup(self,frame,pose,applied,stopped)
            if self.stage==2:
                if self.semantic_worker is not None and not self.semantic_coverage.all():
                    self.stage=1;self.scan_after_panorama=True
                else:self.phase='transit'
            return command
        if self.semantic_coverage.all():
            if not stopped:return np.zeros(2)
            self.stage=2;self.phase='transit';self.status='v3_panorama_semantics_complete'
            return np.zeros(2)
        # Additional measured angles are bounded by the existing 45 s startup
        # budget; missing model results cannot be relabelled as full coverage.
        self.status='v3_panorama_missing_semantic_sectors'
        return np.array([0.,self.config['development']['startup']['angular_speed_rad_s']])

    def _refresh_circle(self):
        key=(self.grid.geometry_epoch,self.grid.revision,
             None if self.checker.anchor is None else tuple(self.checker.anchor))
        if key!=self.circle_version:
            self.circle=CircleMap.from_checker(self.checker,self.radius);self.circle_version=key
            cover=translation_cover(self.config['execution']['control_hz'],
                self.v3['transit_speed_m_s'],self.v3['exploration_speed_m_s'])
            self.reserved_routes=ReservedRoutes(self.circle,self.v3['transit_tracking_reserve_m']+cover)
        return self.circle

    def _planning_circle(self):
        self._refresh_circle()
        return self.reserved_routes

    def _reserved_lease(self,pose,applied,command):
        circle=self._refresh_circle()
        key=(self.circle_version,tuple(pose),tuple(applied),tuple(command))
        if self._reserve_cache is not None and self._reserve_cache[0]==key:
            return self._reserve_cache[1]
        valid,diagnostic=reserved_lease(self.checker,circle,pose,applied,command,
            self.v3['transit_tracking_reserve_m'])
        self.transit_clearance_diagnostic=diagnostic
        self._reserve_cache=(key,valid)
        return valid

    def _transit_stop_replan(self,status):
        self.transit_path=None;self.transit_connector=None;self.transit_brake_pending=True;self.status=status
        return np.zeros(2)

    def _target_available(self,stamp):
        return bool(self.target.fix is not None and self.target.complete_anchor and
                    0<=stamp-self.target.fix['time_s']<=self.settings['docking']['target_memory_s'])

    def _select_handover(self,frame,pose,gaps,require_entry=False):
        circle=self._planning_circle()
        front=max(b['center'][0]+b['size'][0]/2 for b in self.config['robot']['collision_boxes_base'])
        include_exit=self.followup_goal_category is not None
        diagnostics=dict(time_s=float(frame.time_s),source_sequence=int(self.target.fix['sequence']),
            source_time_s=float(self.target.fix['time_s']),maximum_entry_m=self.v3['maximum_exit_distance_m'],
            endpoint_checks=0,blocked_endpoints=0,clear_endpoints=0,route_checks=0,route_rejected=0,
            entry_rejected=0,curve_rejected=0,fragile_rejected=0,lower_bound_pruned=0,
            known_followup_exit_in_cost=include_exit,requires_complete_entry=require_entry,
            entry_committed=False,result='no_reachable_circular_staging')
        options=[]
        for gap in gaps:
            goal=(self.approach_reference.goal(self,gap) if self.approach_reference.active
                  else self.target.candidate_pose(gap,0.))
            minimum=max(self.v3['minimum_entry_length_m'],self.radius+self.v3['staging_extra_m']-front-gap)
            found,counts=staging_candidates(circle,goal,minimum,self.v3['maximum_exit_distance_m'],self.v3['staging_search'])
            for key,value in counts.items():diagnostics[key]+=value
            for length,lateral,staging in found:
                if require_entry and np.linalg.norm(staging[:2]-pose[:2])<=self.v3['reposition_position_tolerance_m']:continue
                direct=float(np.linalg.norm(goal[:2]-staging[:2]))
                lower=float(np.linalg.norm(staging[:2]-pose[:2]))/self.v3['transit_speed_m_s']+direct/self.v3['precision_speed_m_s']
                if include_exit:lower+=direct/self.v3['exit_speed_m_s']
                options.append((lower,gap,length,lateral,staging,goal))
        best=None
        for lower,gap,length,lateral,staging,goal in sorted(options,key=lambda x:x[0]):
            if best is not None and lower>=best[0]:
                diagnostics['lower_bound_pruned']+=1;continue
            curve=entry_curve(staging,goal)
            if curve is None or np.linalg.norm(np.diff(curve[:,:2],axis=0),axis=1).sum()>self.v3['maximum_exit_distance_m']+1e-12:
                diagnostics['curve_rejected']+=1;continue
            diagnostics['route_checks']+=1
            path=circle.plan(pose,staging)
            if path is None:
                diagnostics['route_rejected']+=1;continue
            parts=motion_time(pose,path,curve,self.v3,include_exit);cost=sum(parts.values())
            if best is not None and cost>=best[0]:continue
            if require_entry:
                if not arrival_curve_screen(staging,goal,self.v3['reposition_position_tolerance_m']):
                    diagnostics['fragile_rejected']+=1;continue
                if not path_clear(self.checker,curve,self.v3['entry_tracking_margin_m']):
                    diagnostics['entry_rejected']+=1;continue
            best=(cost,gap,staging,curve,path)
            diagnostics.update(result='circular_handover_selected',selected_length_m=float(length),
                selected_lateral_m=float(lateral),selected_standoff_m=float(gap),
                selected_staging=staging.tolist(),estimated_motion_s=float(cost),estimated_parts_s=parts)
        self.staging_selection_diagnostic=diagnostics
        return best

    def _select_dock(self,frame,pose):
        selected=self._select_handover(frame,pose,[self.v3['entry_standoff_m']])
        if selected is None:
            self.last_failure='no_reachable_circular_staging';return False
        _,gap,staging,curve,path=selected
        # Remote entry stays a proposal; stopped fresh-target checks remain
        # mandatory before committing the complete rectangular path.
        fix=self.target.fix
        source=self.approach_reference.plan if self.approach_reference.active else None
        self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,staging,curve,
            source.target_sequence if source is not None else fix['sequence'],
            source.target_time_s if source is not None else fix['time_s'])
        self.transit_path=path;self.transit_role='target';self.last_failure=None;self.entry_committed=False
        self.selected_standoff=gap;self.local_staging_reposition=False
        return True

    def _prepare_local_entry(self,frame,pose):
        """Certify once from the stopped measured pose, or revise the handover.

        Only measured target geometry and current ray evidence are used. A
        revised handover is a forward circular transit, never a reverse entry
        or an authority to follow the still-provisional rectangular path.
        """
        failures=[]
        gaps=list(dict.fromkeys([self.selected_standoff]+self.v3['entry_standoff_candidates_m']))
        for gap in gaps:
            goal=self.target.candidate_pose(gap,0.)
            curve=None;attempts=[]
            for endpoint in entry_endpoints(pose,goal,gap,
                    self.v3['entry_position_tolerance_m'],self.v3['entry_yaw_tolerance_rad']):
                proposed=entry_curve(pose,endpoint)
                if proposed is None:reason='entry_curve_infeasible'
                elif not path_clear(self.checker,proposed,self.v3['entry_tracking_margin_m']):reason='entry_measured_map_blocked'
                else:
                    curve=proposed;break
                attempts.append(dict(endpoint=endpoint.tolist(),reason=reason))
            if curve is not None:
                self.selected_standoff=gap
                self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,pose,curve,
                    self.target.fix['sequence'],self.target.fix['time_s'])
                self.travel_history.freeze(self.odometry,pose,frame.time_s,getattr(frame,'sequence',-1))
                self.follower=PathFollower(curve);self.phase='entry';self.entry_committed=True
                self.local_staging_reposition=False;self.executed_entry=[pose.tolist()]
                self.entry_target_checked_sequence=None
                self.entry_selection_diagnostic=dict(result='committed_from_actual_stopped_pose',
                    standoff_m=gap,source_sequence=self.target.fix['sequence'],rejected=failures,
                    endpoint=curve[-1].tolist(),endpoint_candidates_rejected=attempts,
                    endpoint_arrival=assess_arrival(curve[-1],goal,gap,
                        self.v3['entry_position_tolerance_m'],self.v3['entry_yaw_tolerance_rad']))
                self.last_failure=None
                return curve
            failures.append(dict(standoff_m=gap,reason=attempts[0]['reason'] if attempts else 'no_endpoint_in_original_arrival_window',
                endpoint_attempts=attempts))
        self.last_failure=failures[0]['reason']
        self.entry_selection_diagnostic=dict(result='no_direct_entry',rejected=failures,
            source_sequence=self.target.fix['sequence'])
        if self.entry_replans>=self.v3['maximum_entry_replans']:
            self.terminal=True;self.status='v3_entry_replan_budget_exhausted';return None
        selected=self._select_handover(frame,pose,gaps,require_entry=True)
        self.entry_selection_diagnostic['arrival_fragile_candidates_rejected']=self.staging_selection_diagnostic['fragile_rejected']
        if selected is None:
            self.status='v3_complete_entry_not_clear'
            self.entry_selection_diagnostic['result']='no_certified_reposition_and_entry'
            return None
        _,gap,staging,curve,path=selected
        self.dock_plan=DockPlan.make(self.odometry.anchor_id,pose,staging,curve,
            self.target.fix['sequence'],self.target.fix['time_s'])
        self.selected_standoff=gap;self.entry_replans+=1
        self.transit_path=path;self.transit_role='target';self.local_staging_reposition=True
        self.entry_committed=False;self.follower=None;self.staging_observe_since=None
        self.stage=2;self.phase='transit';self.status='v3_reselect_staging_before_entry'
        self.entry_selection_diagnostic.update(result='circular_staging_reselected',
            candidates=self.staging_selection_diagnostic['clear_endpoints'],standoff_m=gap,staging_pose=staging.tolist(),
            forward_only=True,entry_committed=False)
        return None

    def _select_exploration(self,frame,pose):
        circle=self._planning_circle()
        candidates=circle.observation_candidates(pose)
        for _,point in self.atlas.rank(candidates,pose,self.category,self.odometry,frame.time_s,circle)[:16]:
            path=circle.plan(pose,point)
            if path is not None:
                self.transit_path=path;self.transit_role='exploration';return True
        self.last_failure='no_reachable_semantic_observation_position';return False

    def _select_bearing_observation(self,frame,pose):
        circle=self._planning_circle()
        recent=self.bearing_guide.recent(frame.time_s,self.category,self.epoch,self.odometry)
        if recent:self.bearing_considered_sequence=recent[-1]['sequence']
        ranked=self.bearing_guide.rank(circle.observation_candidates(pose),pose,frame.time_s,
            self.category,self.epoch,self.odometry)
        if self.leg>0:ranked=sorted(ranked,key=lambda item:float(np.linalg.norm(item[1]-pose[:2])))
        self.bearing_selection_diagnostic=dict(source_sequences=[v['sequence'] for v in recent],
            ranked_candidates=len(ranked),rejected=[],selected=None)
        for _,point,sequence in ranked[:16]:
            path=circle.plan(pose,point)
            if path is not None:
                self.transit_path=path;self.transit_role='bearing_observation'
                self.bearing_route_source=sequence;self.last_failure=None
                self.bearing_selection_diagnostic['selected']=dict(point=point.tolist(),source_sequence=sequence)
                return True
            physical=self._refresh_circle()
            reason=('endpoint_circle_blocked' if not physical.clear(point) else
                'route_reserve_or_connectivity_rejected')
            self.bearing_selection_diagnostic['rejected'].append(dict(point=point.tolist(),reason=reason))
        return False

    def _waiting_for_pivot_reference(self,command):
        if abs(command[0])<1e-10 and abs(command[1])>1e-10:
            if not self.odometry.navigation_pivot_diagnostic.get('enabled',False):
                self.status='v3_wait_for_settled_pivot_reference'
                return True
        return False

    def _travel(self,frame,pose,stopped):
        self.travel_history.record(self.odometry,pose,frame.time_s,getattr(frame,'sequence',-1))
        circle=self._refresh_circle()
        if not circle.clear(pose):
            self.transit_clearance_diagnostic=dict(reason='current_physical_circle_blocked',margin_m=margin(circle,pose))
            self.status='v3_current_circle_needs_observation';return np.zeros(2)
        if self.transit_brake_pending:
            if not stopped:
                self.status='v3_stop_before_clearance_replan';return np.zeros(2)
            self.transit_brake_pending=False
        routes=self._planning_circle()
        target=self._target_available(frame.time_s)
        goal=getattr(self.target,'goal',None)
        if target and self.approach_reference.active:
            self.grid.request_focus([pose[:2],self.approach_reference.goal(self,self.v3['entry_standoff_m'])[:2]])
        elif target and callable(goal):self.grid.request_focus([pose[:2],np.asarray(goal())[:2]])
        elif not target:self.grid.focus_tiles.clear()
        if target:
            self.candidate_inspection.finish(self,'confirmed_target_preempts_observation')
        else:
            if self.leg>0:
                handoff=self.target_handoff.command(self,frame,pose,stopped)
                if handoff is not None:return handoff
            inspection=self.candidate_inspection.command(self,frame,pose,stopped)
            if inspection is not None:
                if inspection[0]>0:
                    original=float(inspection[0]);inspection=inspection.copy()
                    inspection[0]=min(original,speed_cap(margin(circle,pose),self.v3['exploration_speed_m_s'],self.v3['clearance_following']))
                    self.transit_clearance_diagnostic.update(selected_speed_m_s=float(inspection[0]),
                        speed_reduced=bool(inspection[0]<original-1e-9),speed_cap_scope='candidate_observation',
                        physical_circle_extra_m=margin(circle,pose))
                    if inspection[0]<original-1e-9 and not self._gate(pose,inspection):return np.zeros(2)
                return inspection
        if target and self.transit_role!='target':self.transit_path=None
        bearings=self.bearing_guide.recent(frame.time_s,self.category,self.epoch,self.odometry)
        if (not target and self.transit_role=='exploration' and
            len(bearings)>=self.v3['bearing_minimum_observations'] and
            bearings[-1]['sequence']>self.bearing_considered_sequence):self.transit_path=None
        if self.transit_role=='bearing_observation' and not bearings:
            self.transit_path=None;self.transit_role=None;self.bearing_route_source=None
        if self.transit_role=='target' and not target:
            self.transit_path=None;self.dock_plan=None;self.transit_role=None
            self.local_staging_reposition=False
        if self.transit_path is None:
            self.transit_connector=None
            if frame.time_s-self.last_plan_attempt<.5:return np.zeros(2)
            self.last_plan_attempt=frame.time_s
            if self.local_staging_reposition and self.dock_plan is not None:
                _,staging=self.dock_plan.current(self.odometry)
                self.transit_path=routes.plan(pose,staging)
                planned=self.transit_path is not None
            else:
                planned=(self._select_dock(frame,pose) if target else
                    self._select_bearing_observation(frame,pose) or self._select_exploration(frame,pose))
            if not planned:
                self.status='v3_no_circular_route'
                # At a valid circle, obtain new views instead of invoking the
                # former nested semantic/support/geometric recovery machines.
                command=np.array([0.,.2])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                return command if self._gate(pose,command) else np.zeros(2)
        maximum=self.v3['transit_speed_m_s'] if self.transit_role=='target' else self.v3['exploration_speed_m_s']
        command,done=transit_command(pose,self.transit_path,
            speed_cap(margin(circle,pose),maximum,self.v3['clearance_following']),
            endpoint_tolerance=self.v3['reposition_position_tolerance_m'] if self.local_staging_reposition else .04,
            lookahead=self.v3['transit_near_boundary_lookahead_m'] if margin(circle,pose)<.05 else .30)
        if self.transit_connector is None and margin(circle,pose)<routes.reserve and len(self.transit_path)>1:
            if np.linalg.norm(self.transit_path[0]-pose[:2])>.012:
                return self._transit_stop_replan('v3_prepare_current_clearance_connector')
            self.transit_connector=ClearanceConnector(self.transit_path[1],self.v3['clearance_following'])
        if self.transit_connector is not None:
            command,connector_done=self.transit_connector.command(pose,stopped,margin(circle,pose),routes.reserve)
            done=False
            if connector_done:return self._transit_stop_replan('v3_clearance_connector_complete')
            if not command.any():
                self.status='v3_clearance_connector_stopping';return command
        if self._waiting_for_pivot_reference(command):return np.zeros(2)
        if done:
            if not stopped:return np.zeros(2)
            if self.transit_role=='target':
                self.loop_windows.open('stopped_target_handover')
                self.stage=3;self.phase='entry_turn';self.staging_observe_since=None
                self.status='v3_circular_staging_reached'
            else:
                self.loop_windows.open('reached_observation_position')
                self.atlas.visited(pose);self.transit_path=None;self.status='v3_observation_position_reached'
            return np.zeros(2)
        if not command.any():
            return self._transit_stop_replan('v3_transit_tracking_stop_replan')
        if path_deviation(pose,self.transit_path)>self.v3['transit_replan_deviation_m']:
            return self._transit_stop_replan('v3_transit_tracking_stop_replan')
        original=command.copy()
        if command[0]>0:
            # Screen speeds with the inexpensive circle check, then perform
            # the original full native certification only for the chosen one.
            selected=None
            for cap in (float(command[0]),.08,.04):
                if cap>original[0]+1e-9:continue
                candidate=original.copy();candidate[0]=min(candidate[0],cap)
                if self._reserved_lease(pose,self.current_applied,candidate):
                    selected=candidate;break
            if selected is None:
                return self._transit_stop_replan('v3_tracking_reserve_brake_replan')
            command=selected
        if not self._gate(pose,command):
            return self._transit_stop_replan('v3_transit_map_or_sweep_changed')
        self.transit_clearance_diagnostic.update(selected_speed_m_s=float(command[0]),
            speed_reduced=bool(command[0]<original[0]-1e-9),
            path_deviation_m=path_deviation(pose,self.transit_path))
        self.status={'target':'v3_fast_target_transit','bearing_observation':'v3_SAM_bearing_observation_transit',
            'exploration':'v3_semantic_exploration_transit'}[self.transit_role]
        return command

    def _align(self,frame,pose,stopped):
        if self.dock_plan is None:
            self.status='v3_missing_committed_entry';return np.zeros(2)
        poses,staging=self.dock_plan.current(self.odometry)
        if self.phase=='recovery_brake':
            if stopped:self._start_recovery_exit(pose,poses,staging)
            return np.zeros(2)
        if self.phase=='exit':
            diagnostic=getattr(self.dock_plan,'reanchor_diagnostic',None)
            limit=self.v3['fixed_return']
            if diagnostic is not None and (diagnostic['maximum_step_m']>limit['maximum_reanchor_step_m'] or
                    diagnostic['maximum_step_rad']>limit['maximum_reanchor_step_rad']):
                self.status='v3_fixed_return_reanchor_requires_observation';return np.zeros(2)
            if not getattr(self.dock_plan,'binding_valid',True):
                self.status='v3_return_trace_anchor_changed';return np.zeros(2)
            if np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()>self.v3['maximum_exit_distance_m']+1e-12:
                self.status='v3_return_trace_length_changed';return np.zeros(2)
            self.follower.update_path(poses[::-1])
            command,done=self.follower.command(pose,self.v3['exit_speed_m_s'])
            if done:
                if stopped and self._refresh_circle().clear(pose):self._complete_exit()
                return np.zeros(2)
            if self._waiting_for_pivot_reference(command):return np.zeros(2)
            self.status='v3_retracing_entry_to_staging'
            return command if self._gate(pose,command) else np.zeros(2)
        if self.phase=='entry_turn':
            self.travel_history.record(self.odometry,pose,frame.time_s,getattr(frame,'sequence',-1))
            if not self._refresh_circle().clear(pose):
                self.status='v3_staging_circle_changed';return np.zeros(2)
            # A staging proposal can precede newer close-range support fits.
            # Face the current target reference before demanding a fresh
            # stopped semantic view; the committed entry is still built below.
            reference=poses[0,2];source='staging_proposal'
            fix=self.target.fix
            if (fix is not None and self.target.complete_anchor and fix.get('finite_surface_validated',False) and
                    0<=frame.time_s-fix['time_s']<=self.settings['docking']['target_memory_s']):
                current=self.target.goal()
                if current is not None and np.asarray(current).shape==(3,) and np.isfinite(current).all():
                    reference=float(current[2]);source='current_target_goal'
            self.staging_heading_diagnostic=dict(source=source,reference_yaw_rad=float(reference),
                proposed_yaw_rad=float(poses[0,2]),entry_committed=False)
            error=wrap(reference-pose[2])
            if abs(error)>.02:
                self.staging_observe_since=None
                command=np.array([0.,np.clip(1.5*error,-.2,.2)])
                if self._waiting_for_pivot_reference(command):return np.zeros(2)
                self.status='v3_staging_heading'
                return command if self._gate(pose,command) else np.zeros(2)
            if not stopped:return np.zeros(2)
            if self.staging_observe_since is None:self.staging_observe_since=frame.time_s
            self.status='v3_staging_target_confirmation'
            if (frame.time_s-self.staging_observe_since<.3 or not self.target.confirmed(frame.time_s) or
                self.target.fix['time_s']<self.staging_observe_since):return np.zeros(2)
            poses=self._prepare_local_entry(frame,pose)
            if poses is None:return np.zeros(2)
        if self.phase=='entry':
            self.follower.update_path(poses)
            if self.approach_reference.active:
                self.practical_dock.observe(self,frame,pose,poses)
            if self.approach_reference.active:
                allowed,conflict=self.approach_reference.check(self,frame,poses[-1])
                if not allowed:
                    self.practical_dock.since=None;self.practical_dock.samples.clear()
                    self.entry_stop_diagnostic=dict(kind='target_reference' if conflict else 'target_observation_hold',
                        detail=self.approach_reference.diagnostics(),time_s=frame.time_s)
                    if conflict:self._request_entry_recovery('locked_reference_confirmed_contradiction')
                    else:self.status='v3_entry_locked_reference_observation_hold'
                    return np.zeros(2)
            if self.approach_reference.active:
                arrival=self.practical_dock.arrival(self,frame,pose,stopped)
                if arrival is not None:return arrival
            if self.target.confirmed(frame.time_s):
                measured=(self.approach_reference.goal(self,self.selected_standoff) if self.approach_reference.active
                          else self.target.candidate_pose(self.selected_standoff,0.))
                self.entry_target_assessment=assess_arrival(poses[-1],measured,self.selected_standoff,
                    self.v3['entry_position_tolerance_m'],self.v3['entry_yaw_tolerance_rad'])
                if not self.entry_target_assessment['valid']:
                    self._request_entry_recovery('target_reference_changed');return np.zeros(2)
                if self.entry_target_checked_sequence!=self.target.fix['sequence']:
                    # Revalidate the remaining committed path on each new
                    # target observation; every command also retains its full
                    # live native lease and all early-braking checks below.
                    nearest=int(np.argmin(np.linalg.norm(poses[:,:2]-pose[:2],axis=1)))
                    if not path_clear(self.checker,np.vstack((pose,poses[nearest:])),self.v3['entry_tracking_margin_m']):
                        self.entry_stop_diagnostic=dict(kind='remaining_path_collision_or_unknown',time_s=frame.time_s,
                            native_reason=getattr(self.checker,'last_reason',None))
                        self._request_entry_recovery('entry_remaining_map_changed');return np.zeros(2)
                    self.entry_target_checked_sequence=self.target.fix['sequence']
            if self.approach_reference.active and self.practical_dock.correct_since is not None:
                correction=self.practical_dock.correct_heading(self,frame,pose,stopped,poses)
                if correction is not None:return correction
                if self.practical_dock.correct_since is not None:
                    self.entry_stop_diagnostic=dict(kind='trajectory_tracking',time_s=frame.time_s,
                        follower=dict(reason='local_heading_correction_budget_exhausted'))
                    self._request_entry_recovery('entry_trajectory_tracking_rejected');return np.zeros(2)
            command,done=self.follower.command(pose,self.v3['precision_speed_m_s'])
            self.executed_entry.append(pose.tolist())
            self.status='v3_tracking_committed_entry'
            if not done:
                self.confirm_started=None;self.confirm_sequences.clear()
                if not command.any():
                    if (self.approach_reference.active and
                            self.follower.last.get('reason')=='straight_entry_heading_deviation'):
                        correction=self.practical_dock.correct_heading(self,frame,pose,stopped,poses)
                        if correction is not None:return correction
                    self.entry_stop_diagnostic=dict(kind='trajectory_tracking',time_s=frame.time_s,
                        follower=dict(self.follower.last))
                    self._request_entry_recovery('entry_trajectory_tracking_rejected' if self.approach_reference.active
                        else 'entry_tracking_or_map_changed');return np.zeros(2)
                if not self._gate(pose,command):
                    self.entry_stop_diagnostic=dict(kind='motion_collision_or_unknown',time_s=frame.time_s,
                        native_reason=getattr(self.checker,'last_reason',None),follower=dict(self.follower.last))
                    self._request_entry_recovery('entry_motion_collision_or_unknown' if self.approach_reference.active
                        else 'entry_tracking_or_map_changed');return np.zeros(2)
                return command
            if not stopped or not self.target.confirmed(frame.time_s):
                self.confirm_started=None;self.confirm_sequences.clear()
                self.status='v3_stopped_target_reconfirmation';return np.zeros(2)
            measured=(self.approach_reference.goal(self,self.selected_standoff) if self.approach_reference.active
                      else self.target.candidate_pose(self.selected_standoff,0.))
            if self.approach_reference.active:
                allowed,conflict=self.approach_reference.check(self,frame,pose,reserve=False)
                if not allowed:
                    self.confirm_started=None;self.confirm_sequences.clear()
                    self.status='v3_stopped_locked_reference_range_not_confirmed';return np.zeros(2)
            if not assess_arrival(pose,measured,self.selected_standoff)['valid']:
                self.confirm_started=None;self.confirm_sequences.clear()
                self.status='v3_measured_strict_arrival_not_satisfied';return np.zeros(2)
            if self.confirm_started is None:self.confirm_started=frame.time_s
            self.confirm_sequences.add(self.target.fix['sequence'])
            if (frame.time_s-self.confirm_started>=self.v3['stopped_confirmation_s'] and
                len(self.confirm_sequences)>=self.v3['minimum_confirmation_frames']):
                self.terminal=True;self.phase='docked';self.status='arrived_rgbd_confirmed'
            return np.zeros(2)
        return np.zeros(2)

    def _reverse_command_allowed(self,command):
        return bool(self.phase=='exit' and self.stage==3 and self.pending_category is not None
                    and self.dock_plan is not None and self.follower is not None and
                    -.03<=command[0]<0 and abs(command[1])<=.2)

    def _gate(self,pose,command,duration=.4):
        command=np.asarray(command,float)
        if command.shape!=(2,) or not np.isfinite(command).all():return False
        limit=.15 if self.stage==2 else .03
        if abs(command[0])>limit or abs(command[1])>(.4 if self.stage==2 else .2):return False
        if command[0]<0 and not self._reverse_command_allowed(command):return False
        # The complete actuator lease already covers the requested motion and
        # every possible early brake. Do not add a second arbitrary 0.4 s sweep.
        return self._lease_safe(pose,self.current_applied,command)

    def _lease_safe(self,pose,applied,command):
        if np.any(command) and not self.grid.motion_ready():return False
        if command[0]<0 and not self._reverse_command_allowed(command):return False
        self.checker.exit_enabled=bool(self.phase=='exit' and self.pending_category is not None)
        self.checker.startup_rotation=self.stage==1
        anchor=None if self.checker.anchor is None else tuple(self.checker.anchor)
        key=(self.grid.time,self.grid.geometry_epoch,self.grid.revision,self.stage,self.phase,
            self.grid.applied_pose_recovery_revision,self.odometry.correction_revision,
            self.checker.exit_enabled,anchor,tuple(pose),tuple(applied),tuple(command))
        if self._lease_cache is not None and self._lease_cache[0]==key:
            self.lease_cache_hits+=1
            return self._lease_cache[1]
        self.lease_evaluations+=1
        valid=bool(self.checker.certify_native_lease(pose,applied,command))
        if valid and (self.stage==2 or self.phase=='entry_turn'):
            from .motion import circle_lease_safe
            valid=(self._reserved_lease(pose,applied,command) if self.stage==2 else
                bool(circle_lease_safe(self.checker,self._refresh_circle(),pose,applied,command)))
        self._lease_cache=(key,valid)
        return valid

    def _guard_current_support_range(self,frame,pose,command):
        # The selected finite facade and the committed target residual are
        # checked above; all current depth endpoints remain collision vetoes.
        return command

    def _guard_current_frame_view(self,frame,pose,command):
        # Actual RGB-D tracking gates every frame in the inherited pipeline.
        # A predicted view score does not override circular geometric transit.
        return command

    def _packet_goal_assessment(self,tracked):
        return dict(status=self.status,source_sequence=None if self.target.fix is None else self.target.fix['sequence'],
                    selected_by='v3_circular_staging_and_committed_entry',
                    trajectory_id=None if self.dock_plan is None else self.dock_plan.identifier)

    def _update_zero_progress_timeout(self,frame,command,tracked):
        if command.any():self.zero_since=None
        elif self.zero_since is None:self.zero_since=frame.time_s
        elif frame.time_s-self.zero_since>=self.settings['zero_command_timeout_s']:
            self.terminal=True;self.status='nav3d_no_certified_progress'
        if not tracked:return
        pose=self.grid.current_pose
        if self.last_moved_pose is None:
            self.last_moved_pose=pose.copy();self.last_moved_s=frame.time_s
        if np.linalg.norm(pose[:2]-self.last_moved_pose[:2])>.03:
            self.last_moved_pose=pose.copy();self.last_moved_s=frame.time_s
        # Continuous exploratory turning cannot renew progress indefinitely.
        if self.stage==2 and frame.time_s-self.last_moved_s>self.settings['no_translation_timeout_s']:
            self.terminal=True;self.status='v3_no_translational_progress'

    def step_native(self,frame,applied_vw=(0.,0.)):
        epoch=self.grid.geometry_epoch
        packet=self.observe_and_decide(frame,applied_vw)
        if self.grid.geometry_epoch!=epoch:
            self.transit_path=None;self.circle_version=None
        poses,staging=(self.dock_plan.current(self.odometry) if self.dock_plan is not None else (None,None))
        remaining=0. if poses is None else float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum())
        packet['goal_category']=self.category
        packet['semantic_detector_enabled']=self.semantic_worker is not None
        packet['v3']=dict(phase=self.phase,circle_radius_m=self.radius,
            semantic_panorama_bins=self.semantic_coverage.astype(int).tolist(),semantic_sources=self.semantic_records,
            semantic_views=len(self.atlas.views),transit_role=self.transit_role,
            transit_path=None if self.transit_path is None else self.transit_path.tolist(),
            staging_pose=None if staging is None else staging.tolist(),
            entry_path=None if poses is None or not self.entry_committed else poses.tolist(),
            entry_committed=self.entry_committed,
            entry_proposal=None if poses is None or self.entry_committed else poses.tolist(),
            trajectory_id=None if self.dock_plan is None else self.dock_plan.identifier,
            exit_authorized=self.phase=='exit' and self.pending_category is not None,
            exit_remaining_m=remaining,pending_category=self.pending_category,
            last_planning_failure=self.last_failure,entry_replans=self.entry_replans,
            selected_standoff_m=self.selected_standoff,local_staging_reposition=self.local_staging_reposition,
            entry_selection=self.entry_selection_diagnostic,
            entry_target_assessment=self.entry_target_assessment,
            recovery_exit=self.recovery_exit,recovery_reason=self.recovery_reason)
        packet['v3']['candidate_inspection']=self.candidate_inspection.diagnostics()
        packet['v3']['transit_clearance']=self.transit_clearance_diagnostic.copy()
        packet['v3']['transit_tracking_reserve_m']=self.v3['transit_tracking_reserve_m']
        packet['v3']['transit_route_reserve_m']=self.v3['transit_tracking_reserve_m']+translation_cover(
            self.config['execution']['control_hz'],self.v3['transit_speed_m_s'],self.v3['exploration_speed_m_s'])
        packet['v3']['staging_selection']=self.staging_selection_diagnostic
        packet['v3']['return_selection']=self.return_selection
        packet['v3']['return_completed']=self.return_completed
        packet['v3']['return_reanchor']=None if self.dock_plan is None else getattr(self.dock_plan,'reanchor_diagnostic',None)
        packet['v3']['target_handoff']=self.target_handoff.diagnostics()
        packet['v3']['staging_heading_reference']=getattr(self,'staging_heading_diagnostic',None)
        packet['v3']['frontal_handover']=self.frontal.diagnostics()
        packet['v3']['approach_reference']=self.approach_reference.diagnostics()
        packet['v3']['entry_stop_diagnostic']=self.entry_stop_diagnostic
        packet['v3']['practical_docking']=dict(self.practical_dock.last)
        packet['v3']['loop_scheduling']=self.loop_windows.diagnostics()
        packet['v3']['bearing_selection']=self.bearing_selection_diagnostic
        packet['v3']['clearance_connector']=None if self.transit_connector is None else dict(phase=self.transit_connector.phase,point=self.transit_connector.point.tolist())
        packet['v3'].update(bearing_observations=self.bearing_guide.diagnostics(frame.time_s,self.category,self.epoch,self.odometry),
            bearing_route_source=self.bearing_route_source,
            pivot_reference=self.odometry.navigation_pivot_diagnostic.copy())
        self.checker.sync()
        packet['depth_v2']=self.checker.stats()
        return packet

    def shutdown(self):
        if self.semantic_worker is None:return True
        # Native motion has stopped before shutdown. Finish the one in-flight
        # source request before freezing model-call counts and artifacts.
        return self.semantic_worker.close(wait_s=float(getattr(self.semantic_worker.detector,'timeout_s',180.))+1.)
