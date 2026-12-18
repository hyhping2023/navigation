"""Single V3 observation loop, without the retired V2 action planners.

Map construction, registration acceptance and native braking use the original
implementations. This module only owns their order and the V3 task lifecycle.
"""
import math
import time
import uuid
import numpy as np
from femto_dev.navigation import NativeAdapter, Panorama
from .target import TargetTrack
from rgbdnav.policy import ViewCoverage
from rgbdnav.planning import wrap
from rgbd_v3.incremental_map import IncrementalRayMap
from .localization import MeasuredPivotSLAM
from rgbd_v3.loop_windows import LoopWindows


class ObservationLoop:
    def _make_odometry(self,config,adapter):
        return MeasuredPivotSLAM(config,adapter)

    def _make_grid(self,config,odometry):
        return IncrementalRayMap(config,odometry)

    def _make_target(self,config,category,adapter,odometry):
        return TargetTrack(config,category,adapter,odometry)

    def initialize_observation(self, config, category):
        if category not in config['categories']:raise ValueError('Unknown category')
        self.config=config;self.category=category
        self.settings=config['development']['stage2_navigation']
        self.adapter=NativeAdapter(config);self.odometry=self._make_odometry(config,self.adapter)
        self.grid=self._make_grid(config,self.odometry)
        self.loop_windows=LoopWindows()
        self.target=self._make_target(config,category,self.adapter,self.odometry)
        self.target.endpoint_obstacle_count=lambda q:len(self.checker.assess(q,refine=False)['occupied_xyz'])
        self.coverage=ViewCoverage(config);self.panorama=Panorama(config['development']['startup'])
        self.epoch=uuid.uuid4().hex;self.leg=0;self.stage=1;self.terminal=False
        self.status='startup';self.started=None;self.previous_pose=None;self.previous_time=None
        self.current_applied=np.zeros(2);self.native_frame=None;self.total_translation=0.
        self.prior_source=None;self.restore_metadata=None;self.start_prior_anchor=None
        self.prior_lease_checks=0;self.last_geometry_epoch=self.grid.geometry_epoch
        self.goal_assessment=dict(status='unobserved',source_sequence=None)
        # Export compatibility fields, with no legacy planner instances behind them.
        self.route=None;self.route_goal=None;self.blocker=None;self.zero_since=None
        self._lease_cache=None;self.lease_evaluations=0;self.lease_cache_hits=0

    def reset_goal_observation(self, category):
        self.grid.focus_tiles.clear()
        self.category=category;self.epoch=uuid.uuid4().hex;self.leg+=1
        self.target=TargetTrack(self.config,category,self.adapter,self.odometry)
        self.target.endpoint_obstacle_count=lambda q:len(self.checker.assess(q,refine=False)['occupied_xyz'])
        self.goal_assessment=dict(status='unobserved',source_sequence=None)
        self.zero_since=None;self.blocker=None;self._lease_cache=None
        self.bearing_considered_sequence=-1;self.bearing_route_source=None

    def observe_and_decide(self, frame, applied_vw):
        started_wall=time.perf_counter();timing={}
        applied=np.asarray(applied_vw,float)
        if applied.shape!=(2,) or not np.isfinite(applied).all():
            raise ValueError('Invalid receiver actuator feedback')
        self.current_applied=applied;self.native_frame=frame.validate(self.config)
        self._lease_cache=None;self.lease_evaluations=0;self.lease_cache_hits=0
        if self.restore_metadata is not None:
            saved=self.restore_metadata
            offset=frame.time_s-saved['saved_observation_time_s']-max(0.,time.time()-saved['saved_wall_unix_s'])
            for source in self.grid.sources:source.time_s+=offset
            for keyframe in self.odometry.keyframes:keyframe.time_s+=offset
            self.restore_metadata=None
        self.odometry.native_frame=frame
        self.odometry.allow_local_graph_optimization=bool(np.max(abs(applied))<.005)
        blocked=(bool(self.grid.active_tiles&self.grid.dirty) or self.phase.startswith('frontal_') or self.phase in ('entry','exit') or
            (self.phase=='transit' and self.transit_path is not None))
        self.odometry.suspend_loop_closure=not self.loop_windows.allow(applied,
            getattr(self,'_previous_localization_request',None),blocked)
        if self.settings.get('operable',{}).get('optional_task_loop_closure') is False:
            # Do not schedule an elective global graph change on a task
            # handover. Tracking-loss recovery keeps its original authority.
            self.odometry.suspend_loop_closure=True
        pivot=self.odometry.navigation_pivot_allowed(frame.time_s,applied,
            getattr(self,'_previous_localization_request',None))
        self.odometry.stationary_rotation=(self.config['development']['startup']['constrain_pose_to_stationary_rgbd_yaw']
            if self.stage==1 else pivot)
        aligned=self.adapter.aligned_depth_grid(frame)
        timing['sensor_alignment_s']=time.perf_counter()-started_wall
        revision=self.odometry.correction_revision
        began=time.perf_counter();tracking=self.odometry.step(aligned)
        self.loop_windows.record(revision,self.odometry.correction_revision)
        timing['localization_s']=time.perf_counter()-began
        if self.started is None:self.started=frame.time_s
        command=np.zeros(2)
        if not self.terminal and tracking.tracked:
            pose=tracking.pose
            stopped=bool(np.max(abs(applied))<.005)
            if self.previous_pose is not None and not self.odometry.relocalized:
                dt=frame.time_s-self.previous_time
                moved=np.linalg.norm(pose[:2]-self.previous_pose[:2]);turned=abs(wrap(pose[2]-self.previous_pose[2]))
                stopped=bool(moved/dt<=self.config['startup']['stopped_linear_m_s'] and
                    turned/dt<=self.config['startup']['stopped_yaw_rad_s'] and
                    abs(applied[0])<=.005 and abs(applied[1])<=.02)
                self.total_translation+=moved
            self.previous_pose,self.previous_time=pose.copy(),frame.time_s
            began=time.perf_counter();self.grid.integrate(aligned,pose)
            timing['mapping_s']=time.perf_counter()-began
            if self.stage==1:self.coverage.update(aligned,pose,stopped)
            if self.start_prior_anchor is not None and self.odometry.keyframes:
                if self.prior_source is None:self.prior_source=(0,self.odometry.keyframes[0].odom_pose.copy())
                self.checker.anchor=self.odometry.source_pose(*self.prior_source)
                self.start_prior_anchor=self.checker.anchor.copy()
            changed=self.grid.geometry_epoch!=self.last_geometry_epoch
            if changed or self.odometry.relocalized:
                if changed:self.target.reanchor()
                self.transit_path=None;self.circle_version=None
                self.transit_connector=None;self._lease_cache=None;self._reserve_cache=None
                self.last_geometry_epoch=self.grid.geometry_epoch
                # A graph coordinate correction is not physical progress.
                if self.last_moved_pose is not None:self.last_moved_pose=pose.copy()
            began=time.perf_counter();self.update_semantics(frame,pose)
            timing['semantics_s']=time.perf_counter()-began
            began=time.perf_counter()
            timing['current_support_geometry_s']=time.perf_counter()-began
            began=time.perf_counter()
            if changed or self.odometry.relocalized:self.status='nav3d_geometry_changed_brake_and_revalidate'
            elif not self.grid.motion_ready():self.status='v3_local_map_update_pending'
            elif self.stage==1:command=self._startup(aligned,pose,applied,stopped)
            elif self.stage==2:command=self._travel(frame,pose,stopped)
            else:command=self._align(aligned,pose,stopped)
            timing['planning_and_control_s']=time.perf_counter()-began
            if command[0]<0 and not self._reverse_command_allowed(command):
                raise RuntimeError('Stage-2 navigation has no reverse authority')
            began=time.perf_counter()
            if command.any() and not self._lease_safe(pose,applied,command):
                self.blocker=self.checker.diagnostic();command[:]=0
                self.status='nav3d_native_lease_not_certified'
            timing['final_lease_check_s']=time.perf_counter()-began
        elif not self.terminal:
            self.status=tracking.reason
            if self.odometry.loss_since is not None and frame.time_s-self.odometry.loss_since>=self.settings['slam']['tracking_loss_limit_s']:
                self.terminal=True;self.status='nav3d_relocalization_failed'
        if self.stage==1 and frame.time_s-self.started>=self.config['development']['startup']['maximum_s']:
            command[:]=0;self.status='panorama_timeout';self.terminal=True
        if self.stage>=2 and not self.terminal:self._update_zero_progress_timeout(frame,command,tracking.tracked)
        self.goal_assessment=self._packet_goal_assessment(tracking.tracked)
        self._previous_localization_request=command.copy()
        timing['total_s']=time.perf_counter()-started_wall
        return dict(method_revision=self.settings['revision'],policy_revision=self.settings['revision'],
            implementation_revision=self.settings['revision'],goal_profile=self.settings['revision'],
            observation_sequence=frame.sequence,observation_time_s=frame.time_s,clock_id='local_monotonic',
            observation_wall_monotonic_s=started_wall,decision_wall_monotonic_s=time.perf_counter(),
            computation_timings_s=timing,epoch=self.epoch,valid_for_s=self.config['execution']['command_lease_s'],
            command_vw=command.tolist(),receiver_applied_vw=applied.tolist(),stage=self.stage,
            status=self.status,terminal=self.terminal,all_early_brakes_certified=bool(command.any()),
            tracking=dict(tracked=tracking.tracked,reason=tracking.reason,inliers=tracking.inliers,
                depth_residual_m=tracking.depth_residual_m),estimated_pose_se2=tracking.pose.tolist(),
            panorama_fraction=self.coverage.fraction,measured_panorama_rotation_rad=self.panorama.progress,
            stationary_views=self.panorama.views,prior_lease_checks=self.prior_lease_checks,leg=self.leg,
            prior_anchor_se2=None if self.checker.anchor is None else self.checker.anchor.tolist(),
            prior_scope='fixed_start_radius_0p50m_turn_and_departure_not_free_map',start_prior_written_to_map=False,
            continuous_leg_retains_original_start_prior=True,map=self.grid.stats,slam=self.odometry.diagnostics(),
            map_revision=self.grid.revision,geometry_epoch=self.grid.geometry_epoch,
            source_evidence_quality=self.grid.source_eligibility(),body_sweep_reason=self.checker.last_reason,
            blocking_volume=self.blocker,target_confirmed=self.target.confirmed(frame.time_s),
            target_identity_anchor=self.target.complete_anchor,
            stage2_target_association=getattr(self.target,'association_diagnostics',None),
            goal_category=self.category,desired_front_standoff_m=self.selected_standoff,heading_tolerance_rad=self.v3['entry_yaw_tolerance_rad'],
            docking_candidate_assessment=self.goal_assessment,lidar_used=False,oracle_used=False,
            startup_clearance_prior_enabled=True,route_projection_authorizes_motion=False,
            three_stage_experiment=True,cleared_start_departure_prior=True,
            stationary_pose_constraint_during_startup=self.stage==1 and self.odometry.stationary_rotation,
            stationary_pose_constraint_during_navigation=self.stage>=2 and self.odometry.stationary_rotation,
            stationary_navigation_constraint=self.odometry.navigation_pivot_diagnostic,
            startup_xy_drift_directly_measured=not self.odometry.stationary_rotation,
            cleared_start_prior_queries=self.checker.prior_queries,fine_measured_box_queries=self.grid.fine_queries,
            clipped_start_prior_query_samples=self.checker.clipped_prior_queries,
            fine_certified_boxes=len(self.grid.fine_free),
            v3_observation_loop=dict(legacy_action_planners_constructed=False,
                lease_evaluations=self.lease_evaluations,lease_cache_hits=self.lease_cache_hits,
                startup_coverage_updated=self.stage==1))
