"""One ordinary-margin approach after verified parking, before fresh arrival.

Only an explicit development configuration selects this navigator. A closer
configured station is an intent only. It never authorizes
ARRIVE, reduced padding, unknown space, reverse motion or repeated shuttling.
"""
import math
import numpy as np

from rgbnav.clearance_recovery import RecoveryChecker
from rgbnav.depth_safety import reachable_prefix
from rgbnav.laser_front import laser_pose_quality
from rgbnav.object_front import front_errors
from rgbnav.station_confirmation import StationConfirmation
from rgbnav.v72_navigator import copy_front
from rgbnav.v75_task_recovery import V75TaskRecoveryNavigator


class V75LateStationNavigator(V75TaskRecoveryNavigator):
    def reset(self):
        super().reset()
        self.late_considered=False;self.late_pending=None;self.late_active=False
        self.late_require_ordinary=False;self.late_admissions=0
        self.late_record=None;self.late_motion_finished_s=None

    def command_checker(self,grid):
        if self.late_require_ordinary:return RecoveryChecker(grid)
        return super().command_checker(grid)

    def station_geometry_enabled(self):
        return bool(self.station_phase=='observe' and self.config.get('docking_transitions',{}).get('metric_station_geometry_checks'))

    def new_station_confirmation(self):
        if self.metric_installed:return super().new_station_confirmation()
        return StationConfirmation(self.alignment,certificate_field='station_axis_id',measurement_time_field='range_sensor_time_s')

    def station_confirmation_front(self,target,time_s):
        front=super().station_confirmation_front(target,time_s)
        if self.metric_installed:return front
        if front is None or not 0.<=time_s-front.get('range_sensor_time_s',-math.inf)<=.15:return None
        front=copy_front(front)
        if not front.get('center_complete'):
            # A close fridge may leave the image while the previously verified
            # complete middle remains available under the existing partial-view
            # memory contract. Require that contract and agreement with today's
            # C1 normal/tangent; a partial mask alone cannot invent a center.
            cached=target.front_pose(time_s,provisional=True)
            if cached is not None:
                normal=np.asarray(front['normal_xy']);tangent=np.array([-normal[1],normal[0]])
                retained=(cached.get('geometry_ready') and cached.get('latest_surface_consistent')
                    and cached.get('center_source')=='verified_full_extent_with_current_partial_plane'
                    and 0.<=cached.get('anchor_age_s',math.inf)<=self.alignment['verified_memory_s']
                    and normal@cached['normal_xy']>=math.cos(self.alignment['association_angle_rad'])
                    and abs(tangent@(front['center_xy']-cached['center_xy']))<=self.docking['axis_reanchor_distance_m'])
                if retained:
                    front['center_complete']=True
                    front['center_source']='verified_full_extent_with_current_C1_plane'
        # This identifies a parking transaction, not an RGB metric certificate.
        front['station_axis_id']=f'plan{self.plan_id}/station{self.station_id}'
        return front

    def station_confirmation_identity(self,front):
        if self.metric_installed:return super().station_confirmation_identity(front)
        return front.get('station_axis_id') if front is not None else None

    def reset_final_observations(self,stamp):
        self.station_checks=[];self.laser_confirmation_times.clear()
        self.observe_started=stamp;self.last_station_check=-math.inf
        self.station_geometry=self.new_station_confirmation()
        self.station_geometry_sequence_start=None;self.station_geometry_processed_stamp=None
        self.station_geometry_committed=False;self.station_geometry_raw_checks=[]

    def closer_station(self,grid,pose,front,current):
        if front is None or current is None:return None
        values=np.r_[pose,front['center_xy'],front['normal_xy'],front['heading_rad'],current]
        if not np.isfinite(values).all() or not .99<=np.linalg.norm(front['normal_xy'])<=1.01:return None
        checker=RecoveryChecker(grid)
        if not reachable_prefix(checker,pose,self.safety_velocity,[0.,0.],.35):return None
        errors=front_errors(front,pose,current)
        if (abs(errors['lateral_m'])>self.alignment['lateral_tolerance_m']
                or abs(errors['heading_error_rad'])>self.alignment['heading_tolerance_rad']
                or abs(errors['center_bearing_error_rad'])>=.07):return None
        maximum=self.docking.get('handoff_distance_error_m',.20)
        for distance in sorted(self.docking['standoffs_m']):
            if not .02<current-distance<=maximum:continue
            q=np.r_[front['center_xy']+distance*front['normal_xy'],front['heading_rad']]
            if not checker.batch_poses([q]).all():continue
            if not self.parking_turn_clear(grid,q,q[2],reserve=False):continue
            remaining=front_errors(front,pose,distance)['distance_error_m']
            if not 0.<remaining<=maximum+self.alignment['distance_tolerance_m']:continue
            # Check an actual forward route from this stopped heading, rather
            # than silently connecting the robot sideways to the ideal axis.
            if not checker.motion(pose,[max(0.,remaining-.008),0.],1.):continue
            return dict(standoff_m=float(distance),ideal_pose=q.copy(),front=copy_front(front))
        return None

    def maybe_queue_closer_station(self,pose,t):
        if self.late_considered or self.late_pending is not None or self.late_active:return False
        if (self.region_captured or not self.parking or not self.plan_complete
                or self.station_phase!='observe' or self.using_target_view
                or self.clearance_recovery.active or self.emergency_brake_started is not None):return False
        current=self.station_geometry
        if (current is None or not current.records or current.records[-1]['time_s']!=t
                or not current.records[-1]['passed']):return False
        if not self.precision_quality_good or np.max(abs(self.safety_velocity))>.005:return False
        if self.remaining_route_length(pose)>self.forward['parking_position_tolerance_m']:return False
        self.late_considered=True
        front=self.verification_front(self.actual_target,t)
        proposal=self.closer_station(self._grid,pose,front,self.docking_standoff)
        if proposal is None:return False
        proposal.update(requested_s=float(t),original_standoff_m=float(self.docking_standoff),
            previous_station_checks=list(self.station_checks))
        self.late_pending=proposal
        return True

    def arrival_ready(self,target,pose,t,distance,bearing):
        self.record_current_station_geometry()
        self.maybe_queue_closer_station(pose,t)
        if self.late_pending is not None or self.late_active:return False
        ready=super().arrival_ready(target,pose,t,distance,bearing)
        if not self.metric_installed:
            front=self.station_confirmation_front(target,t)
            ready=bool(ready and self.station_geometry is not None and front is not None
                and self.station_geometry.ready(t,self.station_confirmation_identity(front)))
        return ready

    def admit_pending(self,target,pose,t):
        request=self.late_pending
        self.late_pending=None
        if (request is None or t-request['requested_s']>.3 or self.exit_failure is not None
                or self.station_phase!='observe' or self.region_captured
                or not self.precision_quality_good or np.max(abs(self.safety_velocity))>.005
                or not target.confirmed(t)):return False
        front=self.verification_front(target,t)
        if front is None:return False
        original=request['front']
        if (np.linalg.norm(front['center_xy']-original['center_xy'])>.06
                or abs(math.atan2(front['normal_xy'][0]*original['normal_xy'][1]-front['normal_xy'][1]*original['normal_xy'][0],
                    front['normal_xy']@original['normal_xy']))>.08):return False
        proposal=self.closer_station(self._grid,pose,front,request['original_standoff_m'])
        if proposal is None:return False
        self.late_active=self.late_require_ordinary=True;self.late_admissions+=1
        self.docking_standoff=proposal['standoff_m'];self.parking_front=copy_front(proposal['front'])
        self.docking_station=np.r_[proposal['ideal_pose'],0.]
        self.goal=self.parking_anchor=pose.copy();self.plan_start=pose.copy()
        self.path_se2=np.empty((0,3));self.path=self.path_se2[:,:2];self.controller.reset()
        # This is the same object-axis route transaction with a closer scalar
        # standoff. Retain its geometry history; only the stopped station and
        # its observation sequence change.
        self.station_id+=1;self.station_phase='capture_creep'
        self.capture_creep_started=t;self.capture_creep_done=False
        self.parking_verify_started=t;self.terminal=False
        self.reset_final_observations(t)
        self.late_record=dict(requested_s=request['requested_s'],admitted_s=float(t),
            original_standoff_m=request['original_standoff_m'],selected_standoff_m=self.docking_standoff,
            start_pose=pose.tolist(),front=copy_front(proposal['front']),ordinary_margin_m=self._grid.motion_margin,
            previous_confirmation_discarded=True,previous_station_checks=request['previous_station_checks'],
            new_post_motion_observations_required=True)
        self.plan_info=dict(planner='late_verified_single_forward_approach',complete=True,
            full_sweep_checked=True,known_forward_route_checked=True,ordinary_margin_m=self._grid.motion_margin,
            arrival_permission=False)
        return True

    def finish_capture_creep(self,pose,t):
        late=self.late_active
        if late:
            self.late_active=False;self.late_motion_finished_s=float(t)
            self.parking_verify_started=t;self.reset_final_observations(t)
        return super().finish_capture_creep(pose,t)

    def step(self,grid,geometry,target,t):
        if self.late_pending is None and not self.late_active:
            return super().step(grid,geometry,target,t)
        self.update_actuator_velocity(t)
        base=geometry.map_from_base;pose=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
        self._grid,self._pose,self.time_s=grid,pose,t
        self.unfiltered_target=self.actual_target=self._raw_target=target
        self.precision_quality_good=laser_pose_quality(geometry,t,self.docking)
        if geometry.tracked:self.update_terminal_front(geometry,target,t)
        if self.late_pending is not None:
            if self.admit_pending(target,pose,t):
                return self.output([0.,0.],'late_station_approach_admitted',{})
            return super().step(grid,geometry,target,t)
        if not geometry.tracked or not self.precision_quality_good:
            expired=t-self.capture_creep_started>=3.
            return self.output([0.,0.],'late_station_wait_for_reliable_pose',{},
                failure='localization_lost' if expired else None)
        if not target.confirmed(t):
            return self.output([0.,0.],'late_station_target_unverified',{},failure='target_front_unverified')
        return self.capture_creep_step(grid,pose,t)

    def output(self,command,reason,info,*,failure=None,terminal=False):
        if (self._pose is not None and np.max(abs(np.asarray(command)))<=1e-9
                and failure is None and self.station_geometry_enabled()):
            self.record_current_station_geometry(command=command,velocity=self.safety_velocity,failure=failure)
            self.maybe_queue_closer_station(self._pose,self.time_s)
        # A pending/active approach can never inherit an old terminal flag.
        if self.late_pending is not None or self.late_active:
            terminal=False;self.terminal=False
        result=super().output(command,reason,info,failure=failure,terminal=terminal)
        if result.get('failure') and self.late_pending is not None:self.late_pending=None
        record=self.late_record
        if record is not None:
            record={k:({name:value.tolist() if hasattr(value,'tolist') else value for name,value in v.items()}
                if k=='front' else v) for k,v in record.items()}
        result['controller_state'].update(late_station_considered=self.late_considered,
            late_station_pending=self.late_pending is not None,late_station_active=self.late_active,
            late_station_admissions=self.late_admissions,late_station_record=record,
            late_station_motion_finished_s=self.late_motion_finished_s,
            late_station_requires_ordinary_margin=self.late_require_ordinary)
        return result
