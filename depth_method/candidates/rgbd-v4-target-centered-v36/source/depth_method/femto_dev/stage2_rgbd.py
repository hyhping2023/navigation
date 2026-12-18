"""Independent stage-2 revision: validated endpoints, routes and active views.

Inspired by RGB-D mapping/Nav2 and receding-horizon view planning. These are
local implementations, not imported RTAB-Map/nvblox/SLAM backends. Unknown
space, the original fixed prior and the native motion lease remain unchanged.
"""
import math
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from .full36 import Full36Policy, load_full36
from .stage2_targets import FiniteSurfaceTracker
from .stage2_routes import body_occupancy, grid_route, waypoint_on_path
from rgbdnav.contracts import base_from_optical, pose_matrix, transform
from rgbdnav.planning import advance, sweep, wrap
from rgbnav.motion_lease import leased_motion_safe


def load_stage2():
    config=deepcopy(load_full36())
    config['development']['stage2_navigation']=json.loads(
        (Path(__file__).resolve().parents[1]/'config/femto_stage2_v1.json').read_text())
    for key in ['unknown_traversable','map_clearing_recovery','reverse_allowed',
                'predicted_visibility_writes_map','lidar_used','SLAM_backend_replaced']:
        if config['development']['stage2_navigation'][key]:
            raise ValueError('Unregistered stage-2 information or motion condition: '+key)
    return config


class Stage2Policy(Full36Policy):
    def __init__(self,config,category,detector=None,peek_side=0):
        super().__init__(config,category,detector,peek_side)
        self.settings=config['development']['stage2_navigation']
        self.target=FiniteSurfaceTracker(config,category,self.adapter)
        self.target.endpoint_obstacle_count=lambda goal:body_occupancy(self.grid,goal)[0]
        self.current_applied=np.zeros(2)
        self._reset_stage2()

    def _reset_stage2(self):
        self.route=None;self.route_time=-math.inf;self.route_goal=None
        self.view=None;self.visited_views=[];self.view_count=0;self.view_total_s=0.
        self.stage2_started=None;self.last_view_pose=None;self.last_progress_pose=None
        self.last_progress_s=None;self.stage2_failure=None
        self.goal_assessment={'status':'unobserved'};self.action_audit={}
        self.rollout_audit=[]

    def set_goal(self,category):
        super().set_goal(category)
        self.target=FiniteSurfaceTracker(self.config,category,self.adapter)
        self.target.endpoint_obstacle_count=lambda goal:body_occupancy(self.grid,goal)[0]
        self._reset_stage2()

    def assess_goal(self):
        if self.target.fix is None:
            return dict(status='unobserved',source_sequence=None)
        goal=self.target.goal();count,outside=body_occupancy(self.grid,goal)
        report=dict(status='pending_depth_evidence',source_sequence=int(self.target.fix['sequence']),
                    goal_se2=goal.tolist(),occupied_voxels=count,route_certified=False)
        if not self.target.fix.get('finite_surface_validated',False):
            report['status']='rejected_surface_geometry'
        elif outside:
            report['status']='rejected_map_boundary'
        elif count:
            report['status']='rejected_obstacle'
        else:
            reason=self.checker.last_reason
            if self.checker.batch_poses([goal])[0]:
                report['status']='certified_endpoint'
            self.checker.last_reason=reason
        return report

    def _gate(self,pose,command,duration=.4):
        command=np.asarray(command,float)
        if command[0]<0 or command[0]>.120001 or abs(command[1])>.400001:
            return False
        return bool(np.any(command) and sweep(self.checker,pose,command,duration) and
                    leased_motion_safe(self.checker,pose,self.current_applied,command))

    def _local_route_command(self,pose,goal):
        """Follow the route with safe alternate curvatures, not just goal bearing."""
        distance=np.linalg.norm(np.asarray(goal)[:2]-pose[:2])
        bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0]);error=wrap(bearing-pose[2])
        preferred=float(np.clip(1.5*error,-.4,.4));actions=[]
        for speed in [.12,.06,.025]:
            if abs(error)>.65:
                continue
            for rate in [preferred,0.,.25,-.25,.4,-.4]:
                actions.append((speed,rate))
        if abs(error)>.02:
            actions.append((0.,math.copysign(min(.4,abs(error)*1.5),error)))
        scored=[];seen=set();self.rollout_audit=[]
        actions=sorted(actions,key=lambda cmd:np.linalg.norm(advance(pose,cmd,.4)[:2]-goal[:2])+
                       .12*abs(wrap(bearing-advance(pose,cmd,.4)[2])))
        for values in actions:
            if values in seen:
                continue
            seen.add(values);command=np.array(values)
            if not self._gate(pose,command):
                continue
            future=advance(pose,command,.4)
            lookahead=sweep(self.checker,pose,command,self.settings['lookahead_s'])
            cost=(np.linalg.norm(future[:2]-goal[:2])+.12*abs(wrap(bearing-future[2]))+
                  (.06 if command[0]>0 and not lookahead else 0.))
            self.rollout_audit.append(dict(command_vw=command.tolist(),lookahead_certified=lookahead,cost=float(cost)))
            scored.append((cost,command,lookahead))
            if lookahead:
                return command,True
            if len(scored)>=4:
                break
        if not scored:
            return None,False
        _,command,lookahead=min(scored,key=lambda x:x[0])
        return command,lookahead

    def _view_probes(self,pose,goal):
        """Unknown sampled body-corridor volumes used only for potential gain."""
        yaw=pose[2] if goal is None else math.atan2(goal[1]-pose[1],goal[0]-pose[0])
        direction=np.array([math.cos(yaw),math.sin(yaw)]);left=np.array([-direction[1],direction[0]])
        points=np.array([[*(pose[:2]+a*direction+b*left),z]
                         for a in [.30,.45,.65,.9,1.2]
                         for b in [-.30,-.20,0,.20,.30]
                         for z in [.15,.35,.70,.95,1.075]])
        cells=self.grid.cells(points[:,:2]);zi=np.floor((points[:,2]-self.grid.p['z_min_m'])/self.grid.z_resolution).astype(int)
        valid=self.grid.inside(cells)&(zi>=0)&(zi<len(self.grid.z))
        points=points[valid];cells=cells[valid];zi=zi[valid]
        free=self.grid.free_voxels()[cells[:,0],cells[:,1],zi]
        occupied=self.grid.occupied[cells[:,0],cells[:,1],zi]
        return points[~free & ~occupied]

    def _view_gain(self,pose,points,goal):
        if not len(points):
            return 0.
        world_from_camera=pose_matrix(pose)@base_from_optical(self.config['camera'])
        camera=transform(points,np.linalg.inv(world_from_camera));depth=camera[:,2]
        k=np.asarray(self.config['camera']['K']);uv=camera[:,:2]/np.maximum(depth[:,None],1e-9)*np.diag(k)[:2]
        valid=(depth>=self.config['camera']['depth_min_m'])&(depth<=self.grid.p['integration_max_depth_m'])
        valid &= (np.linalg.norm(uv,axis=1)<=self.config['camera']['width']/2-2)
        # Observed obstacles occlude predicted views. Unknown rays still only
        # provide a potential score and never become free-space evidence.
        for fraction in np.linspace(.1,.95,12):
            rays=world_from_camera[:3,3]+fraction*(points-world_from_camera[:3,3])
            cells=self.grid.cells(rays[:,:2]);zi=np.floor((rays[:,2]-self.grid.p['z_min_m'])/self.grid.z_resolution).astype(int)
            inside=self.grid.inside(cells)&(zi>=0)&(zi<len(self.grid.z))
            hit=np.zeros(len(points),bool)
            hit[inside]=self.grid.occupied[cells[inside,0],cells[inside,1],zi[inside]]
            valid &= ~hit
        near=np.linalg.norm(points[:,:2]-pose[:2],axis=1)<.60
        upper=points[:,2]>=.80
        weights=1.+3.*near+2.*(near & upper)
        return float(weights[valid].sum())

    def _begin_view(self,frame,pose,stopped,goal,reason):
        if not stopped:
            self.status='stage2_brake_before_observation';return np.zeros(2)
        if self.view_count>=self.settings['max_observation_views'] or self.view_total_s>=self.settings['observation_budget_s']:
            self.stage2_failure='stage2_observation_budget_exhausted'
            self.status=self.stage2_failure;return np.zeros(2)
        probes=self._view_probes(pose,goal);options=[]
        for delta in self.settings['observation_angles_rad']:
            target=wrap(pose[2]+delta)
            if any(np.linalg.norm(pose[:2]-q[:2])<.12 and abs(wrap(target-q[2]))<.20 for q in self.visited_views):
                continue
            future=np.array([*pose[:2],target]);gain=self._view_gain(future,probes,goal)
            if gain<=0:
                continue
            command=np.array([0.,math.copysign(.25,delta)])
            if not self._gate(pose,command,abs(delta)/.25):
                continue
            options.append((gain-.5*abs(delta),target,gain))
        if not options:
            self.status='stage2_no_certified_observation_pose';return np.zeros(2)
        _,yaw,gain=max(options,key=lambda x:x[0])
        self.view_count+=1
        self.view=dict(yaw=yaw,mode='turn',started=frame.time_s,reason=reason,potential_gain=gain)
        self.visited_views.append(np.array([*pose[:2],yaw]))
        return self._execute_view(frame,pose,stopped)

    def _execute_view(self,frame,pose,stopped):
        state=self.view
        if frame.time_s-state['started']>self.settings['one_observation_limit_s']:
            self.view_total_s+=frame.time_s-state['started'];self.view=None
            self.status='stage2_observation_timeout';return np.zeros(2)
        if state['mode']=='turn':
            error=wrap(state['yaw']-pose[2])
            if abs(error)>.025:
                command=np.array([0.,float(np.clip(1.5*error,-.25,.25))])
                if self._gate(pose,command):
                    self.status='stage2_certified_active_view_turn';return command
                self.view_total_s+=frame.time_s-state['started'];self.view=None
                self.status='stage2_observation_turn_changed';return np.zeros(2)
            if not stopped:
                self.status='stage2_observation_brake';return np.zeros(2)
            state['mode']='observe';state['until']=frame.time_s+self.settings['observation_hold_s']
        if frame.time_s<state['until']:
            self.status='stage2_stopped_depth_observation';return np.zeros(2)
        self.view_total_s+=frame.time_s-state['started'];self.view=None
        self.last_view_pose=pose.copy();self.route_time=-math.inf
        self.status='stage2_observation_complete_replan';return np.zeros(2)

    def _travel(self,frame,pose,stopped):
        if self.stage2_started is None:
            self.stage2_started=frame.time_s;self.last_progress_s=frame.time_s
            self.last_progress_pose=pose.copy();self.last_view_pose=pose.copy()
        if self.stage2_failure:
            self.status=self.stage2_failure;return np.zeros(2)
        if np.linalg.norm(pose[:2]-self.last_progress_pose[:2])>=.05:
            self.last_progress_pose=pose.copy();self.last_progress_s=frame.time_s
        if frame.time_s-self.last_progress_s>self.settings['no_translation_timeout_s']:
            self.stage2_failure='stage2_no_translation_progress';self.status=self.stage2_failure;return np.zeros(2)
        if self.view is not None:
            return self._execute_view(frame,pose,stopped)
        self.goal_assessment=self.assess_goal();self.action_audit=deepcopy(self.goal_assessment)
        remembered=(self.target.complete_anchor and self.target.fix is not None and
                    frame.time_s-self.target.fix['time_s']<60)
        goal=None;role='exploration'
        if remembered and self.goal_assessment['status']=='certified_endpoint':
            goal=self.target.goal();role='station_approach'
            if np.linalg.norm(goal[:2]-pose[:2])<=self.close['approach_handover_m']:
                self.status='stage2_certified_endpoint_brake'
                if stopped:
                    self.stage=3;self.status='stage2_certified_alignment_handover'
                return np.zeros(2)
        elif remembered and self.goal_assessment['status']=='pending_depth_evidence':
            # Navigate to an observation distance, not an unproved docking pose.
            goal=self.target.goal().copy();goal[:2]+=self.target.fix['normal']*self.settings['observation_standoff_extra_m']
            role='station_observation_approach'
        if goal is None:
            candidates=self.corridor_goals(pose)
            if candidates:
                _,goal=max(candidates,key=lambda x:x[0])
        if goal is None:
            return self._begin_view(frame,pose,stopped,None,'no_measured_route_goal')
        if (self.route is None or frame.time_s-self.route_time>=self.settings['replan_period_s'] or
                np.linalg.norm(goal[:2]-self.route_goal[:2])>.15):
            self.route=grid_route(self.grid,self.checker.anchor,pose,goal,self.settings['route_max_expansions'])
            self.route_goal=goal.copy();self.route_time=frame.time_s
        waypoint=waypoint_on_path(self.route['path'],pose,self.settings['path_lookahead_m'])
        if waypoint is None or np.linalg.norm(waypoint[:2]-pose[:2])<.055:
            self.route_time=-math.inf
            return self._begin_view(frame,pose,stopped,goal,'route_reaches_evidence_boundary')
        command,future_certified=self._local_route_command(pose,waypoint)
        if command is None:
            self.route_time=-math.inf
            return self._begin_view(frame,pose,stopped,goal,'local_route_not_certified')
        if (command[0]>0 and not future_certified and
                np.linalg.norm(pose[:2]-self.last_view_pose[:2])>=self.settings['preemptive_observation_distance_m']):
            return self._begin_view(frame,pose,stopped,goal,'preemptive_future_volume_gap')
        self.status='stage2_'+role+'_on_measured_route'
        return command

    def _align(self,frame,pose,stopped):
        self.goal_assessment=self.assess_goal()
        if self.goal_assessment['status']!='certified_endpoint':
            self.arrival_frames=[];self.stage=2
            self.status='stage2_updated_endpoint_requires_observation';return np.zeros(2)
        return super()._align(frame,pose,stopped)

    def step_native(self,frame,applied_vw=(0.,0.)):
        result=super().step_native(frame,applied_vw)
        display=self.assess_goal() if result['tracking']['tracked'] else dict(status='tracking_unavailable')
        result.update(policy_revision=self.settings['revision'],goal_profile=self.settings['revision'],
                      docking_candidate_assessment=display,action_goal_assessment=self.action_audit,
                      stage2_route=self.route,stage2_observation=self.view,stage2_observation_count=self.view_count,
                      stage2_observation_elapsed_s=self.view_total_s,stage2_rollouts=self.rollout_audit,
                      route_projection_authorizes_motion=False)
        return result
