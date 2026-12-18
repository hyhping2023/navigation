"""Pursue detected instances; dock at measured support-edge axis intersections."""
import math
import numpy as np
from .v72_navigator import V72Navigator,copy_front
from .boundary_docking import support_boundary_candidates,target_view_goals
from .laser_front import fit_laser_support_candidate
from .curvature_map import ArcChecker
from .waypoint_navigator import wrap


class PursuitTarget:
    """Planning availability is deliberately distinct from metric confirmation."""
    def __init__(self,target,hint,front=None):self.target,self.hint,self.front=target,hint,front
    def __getattr__(self,name):return getattr(self.target,name)
    @property
    def center(self):
        return self.target.center if self.target.center is not None else self.hint['center_xyz'].copy()
    def confirmed(self,t):return self.target.confirmed(t) or self.hint is not None
    def bearing_error(self,pose,t):
        if (getattr(self.target,'visual_bearing_map',None) is not None
                and t-getattr(self.target,'visual_last_seen',-1e6)<self.target.config['landmarks']['freshness_s']):
            return self.target.bearing_error(pose,t)
        return wrap(math.atan2(self.center[1]-pose[1],self.center[0]-pose[0])-pose[2])
    def front_pose(self,t,*,provisional=False):
        if self.front is not None:return copy_front(self.front) if provisional or self.front['ready'] else None
        return self.target.front_pose(t,provisional=provisional)


class V73Navigator(V72Navigator):
    def reset(self):
        super().reset()
        self.actual_target=None;self.pursuit_active=False;self.pursuit_transitions=0
        self.boundary_front=None;self.boundary_selection=None;self.boundary_samples=[]
        self.last_boundary_check=-1e6;self.view_goals_override=None
        self.target_view_transits=0;self.using_target_view=False
        self.boundary_required=False

    def boundary_settings(self):
        return {**self.config['boundary_docking'],'standoffs_m':self.docking['standoffs_m']}

    def inspection_goals(self, grid, pose, target, t):
        return target_view_goals(grid, pose, target.center)

    def rank_support_candidates(self, grid, pose, center, candidates):
        return sorted(candidates, key=lambda item:(not item['raw_C1_plane_refined'],
            item.get('support_gap_m',np.linalg.norm(item['center_xy']-np.asarray(center)[:2]))
            +.25*np.linalg.norm(item['center_xy']-pose[:2])))

    def refine_support_candidate(self,candidate,target,geometry,t):
        result=dict(candidate,raw_C1_plane_refined=False)
        if geometry is None:return result
        seed={k:candidate[k] for k in ('center_xy','normal_xy','heading_rad')}
        seed['geometry_ready']=False
        # Monocular range bias may shift a planning seed. This wider candidate
        # search grants no arrival permission; final C1 confirmation keeps its
        # original .12m/.20m ROI and all quality/position/freshness thresholds.
        measured=fit_laser_support_candidate(seed,geometry,self.config,t,normal_radius_m=.35,tangent_radius_m=.30)
        if measured is None:return result
        center=measured['center_xy'];normal=measured['normal_xy']
        ray=getattr(target,'visual_ray_xy',None);camera=getattr(target,'visual_camera_xy',None)
        fresh_full=bool(getattr(target,'visual_horizontal_complete',False)
            and 0.<=t-getattr(target,'visual_last_seen',-1e6)<.6)
        center_source='semantic_axis_intersected_with_current_C1_plane'
        if fresh_full and ray is not None and camera is not None and abs(normal@ray)>.2:
            parameter=float(normal@(center-camera)/(normal@ray))
            visual_center=camera+parameter*ray
            if parameter>0. and np.linalg.norm(visual_center-center)<=.12:
                center=visual_center
                center_source='fresh_complete_SAM_ray_intersected_with_current_C1_plane'
        result.update(center_xy=center,normal_xy=normal,heading_rad=measured['heading_rad'],
            raw_C1_plane_refined=True,planning_plane_time_s=float(geometry.lidar_time_s),
            planning_plane_points=measured['laser_plane_points'],
            planning_plane_rmse_m=measured['laser_plane_rmse_m'],center_source=center_source)
        result['support_gap_m']=abs(float(normal@(np.asarray(candidate['object_center_xy'])-center)))
        return result

    def prepare_support_front(self,grid,pose,target,hint,t,geometry=None):
        # Freeze station geometry, not its image age. Fresh associated SAM
        # observations still certify visibility while the robot is parked.
        if self.boundary_front is not None:
            front=self.boundary_front
            stamp=max(getattr(target,'visual_last_seen',-1e6),target.last_seen)
            front['last_seen_s']=stamp
            front['ready']=bool(front['geometry_ready'] and target.confirmed(t) and 0.<=t-stamp<.6)
            if stamp not in front['observation_times_s']:
                front['observation_times_s']=sorted(front['observation_times_s']+[stamp])
        if self.region_captured or self.station_phase in ('settle','align','observe'):return
        if target.center is None and hint is not None and not hint['metric_position']:return
        original=target.front_pose(t,provisional=True)
        if (original is not None and original.get('geometry_ready') and self.boundary_front is not None
                and original['normal_xy']@self.boundary_front['normal_xy']<math.cos(.5)):
            self.boundary_front=self.boundary_selection=None;self.boundary_samples=[]
            self.axis_anchor=copy_front(original)
            self.docking_station=self.goal=self.plan_start=None
            self.controller.reset()
        if self.boundary_front is None and original is not None:
            n=original['normal_xy'];c=original['center_xy'];yaw=original['heading_rad']
            feasible=any(self.station_intent_clear(grid,np.r_[c+d*n,yaw]) for d in self.docking['standoffs_m'])
            if feasible and not self.boundary_required:return
            self.boundary_required=True
        if t-self.last_boundary_check<.5:return
        self.last_boundary_check=t
        center=target.center if target.confirmed(t) else hint['center_xyz'] if hint else target.center
        if center is None:return
        # A measured facade is useful even before extra future-turn reserve is
        # available. Its candidate still needs an exact known-free rectangle;
        # actual station selection and every motion keep their original gates.
        candidates=support_boundary_candidates(grid,pose,center,self.boundary_settings(),axis=original)
        candidates=[self.refine_support_candidate(item,target,geometry,t) for item in candidates]
        if hasattr(self,'accept_support_candidate'):
            candidates=[item for item in candidates if self.accept_support_candidate(item)]
        if original is not None and original.get('geometry_ready') and geometry is not None:
            seed=dict(center_xy=np.asarray(original['center_xy']).copy(),normal_xy=np.asarray(original['normal_xy']).copy(),
                heading_rad=original['heading_rad'],object_center_xy=np.asarray(center)[:2].copy(),
                source='observed_C1_support_edge_axis_intersection',standoff_m=float(self.docking['standoffs_m'][0]),
                edge_points=0,edge_rmse_m=0.,cost=0.)
            seed=self.refine_support_candidate(seed,target,geometry,t)
            if seed['raw_C1_plane_refined'] and (not hasattr(self,'accept_support_candidate') or self.accept_support_candidate(seed)):
                q=np.r_[seed['center_xy']+seed['standoff_m']*seed['normal_xy'],seed['heading_rad']]
                seed.update(station=np.r_[q,0.],edge_points=seed['planning_plane_points'],
                    edge_rmse_m=seed['planning_plane_rmse_m'],geometry_only_seed=True)
                candidates.append(seed)
        if not candidates:return
        checker=ArcChecker(grid)
        for item in candidates:
            q=np.r_[item['center_xy']+item['standoff_m']*item['normal_xy'],item['heading_rad']]
            item['station_reservation_available']=bool(checker.batch_poses([q],require_known=True).all()
                and self.station_intent_clear(grid,q))
        candidates=self.rank_support_candidates(grid,pose,center,candidates)
        chosen=candidates[0]
        if self.boundary_selection is not None:
            previous=self.boundary_selection
            matching=[item for item in candidates if item['normal_xy']@previous['normal_xy']>math.cos(.15)
                and item['raw_C1_plane_refined']==chosen['raw_C1_plane_refined']
                and (not self.config.get('continuous_docking',{}).get('enabled')
                    or item['station_reservation_available']==chosen['station_reservation_available'])
                and item.get('support_gap_m',0.)<=chosen.get('support_gap_m',0.)+.15
                and abs(float(previous['normal_xy']@(item['center_xy']-previous['center_xy'])))<.1]
            if matching:chosen=min(matching,key=lambda item:np.linalg.norm(item['center_xy']-previous['center_xy']))
        old=self.boundary_front
        stable=old is not None and old['normal_xy']@chosen['normal_xy']>math.cos(.15) and np.linalg.norm(old['center_xy']-chosen['center_xy'])<.15
        if not stable:self.boundary_samples=[]
        self.boundary_samples.append((t,pose[:2].copy()));self.boundary_samples=self.boundary_samples[-30:]
        bases=np.array([p for _,p in self.boundary_samples]);baseline=float(np.linalg.norm(bases[:,None]-bases[None,:],axis=2).max())
        stamp=max(getattr(target,'visual_last_seen',-1e6),target.last_seen)
        verified=bool(target.confirmed(t) and baseline>=.06 and t-self.boundary_samples[0][0]>=.3)
        self.boundary_front=dict({k:chosen[k] for k in ('center_xy','normal_xy','heading_rad','source')},
            geometry_ready=verified,ready=bool(verified and t-stamp<.6),last_seen_s=stamp,
            observation_times_s=sorted(set([stamp]+(old['observation_times_s'] if stable else []))),
            center_complete=bool(getattr(target,'visual_horizontal_complete',False)),
            center_source=chosen.get('center_source','semantic_target_axis_intersected_with_observed_support_edge'),
            view_baseline_m=baseline,plane_rmse_m=chosen['edge_rmse_m'],edge_points=chosen['edge_points'],
            object_center_xy=np.asarray(center)[:2].copy(),
            **{k:chosen[k] for k in ('raw_C1_plane_refined','planning_plane_time_s','planning_plane_points',
                'planning_plane_rmse_m','station_reservation_available') if k in chosen})
        self.boundary_selection=chosen
        upgrade=bool(verified and chosen['raw_C1_plane_refined'] and self.axis_anchor is not None
            and (not self.axis_anchor.get('raw_C1_plane_refined') or not self.axis_anchor.get('geometry_ready')))
        if self.axis_anchor is None or self.axis_anchor.get('source')!=chosen['source'] or upgrade:
            self.axis_anchor=copy_front(self.boundary_front)
            self.axis_first_seen=t if self.axis_first_seen is None else self.axis_first_seen
            self.docking_station=self.goal=self.plan_start=None
            self.planning_trigger='observed_obstacle_edge_axis_intersection'
            self.controller.reset()
        if self.docking_standoff is None:self.docking_standoff=float(self.docking['standoffs_m'][0])

    def candidate_goals(self,grid,pose,target,t):
        if self.view_goals_override is not None:return self.view_goals_override,False
        if self.axis_anchor is None:
            self.front_plan_kind='target_directed_reobservation'
            return self.inspection_goals(grid,pose,target,t),False
        goals,near=super().candidate_goals(grid,pose,target,t)
        # A tentative cue can initiate motion, never final parking or ARRIVE.
        actual=self.actual_target or target
        front=target.front_pose(t,provisional=True)
        return goals,bool(near and actual.confirmed(t) and front is not None and front.get('geometry_ready'))

    def replan(self,grid,pose,target,time_s,*,docking=False):
        self.using_target_view=False
        if not self.region_captured:self.parking_geometry_anchor=None
        super().replan(grid,pose,target,time_s,docking=docking)
        # A normal reserved parking plan needs the same independent current
        # C1 verification as an early goal-region capture. Neither branch may
        # declare arrival from the cached raster boundary alone.
        if (self.parking and self.parking_front is not None
                and self.parking_front.get('geometry_ready')):
            self.parking_geometry_anchor=copy_front(self.parking_front)
        if self.goal is not None or self.region_captured:return
        primary=dict(self.plan_info)
        goals=self.inspection_goals(grid,pose,target,time_s)
        if not len(goals):return
        self.view_goals_override=goals
        try:super().replan(grid,pose,target,time_s,docking=False)
        finally:self.view_goals_override=None
        self.parking=False;self.parking_anchor=self.parking_front=None;self.station_reserved=False
        self.goal_role='target_reobservation';self.using_target_view=self.goal is not None
        self.target_view_transits+=int(self.using_target_view)
        self.plan_info.update(target_directed_inspection=True,primary_docking_plan=primary,
            arrival_permission=False)

    def station_detection_due(self,t):
        if super().station_detection_due(t):return True
        if (not self.pursuit_active or self.actual_target is None or self._pose is None
                or abs(self.safety_velocity[0])>.05 or abs(self.safety_velocity[1])>.08):return False
        center=self.actual_target.center
        if center is None:
            hint=self.actual_target.pursuit(t)
            if hint is None:return False
            center=hint['center_xyz']
        bearing=wrap(math.atan2(center[1]-self._pose[1],center[0]-self._pose[0])-self._pose[2])
        return bool(abs(bearing)<.2 and t-self.last_station_check>=.3)

    def arrival_ready(self,target,pose,t,distance,bearing):
        if self.actual_target is None or not self.actual_target.confirmed(t):return False
        if not self.support_semantically_associated(t):return False
        return super().arrival_ready(target,pose,t,distance,bearing)

    def support_semantically_associated(self,t):
        if self.boundary_front is None or self.actual_target is None:return True
        original=self.actual_target.front_pose(t,provisional=True)
        return bool(original is None or not original.get('geometry_ready')
            or original['normal_xy']@self.boundary_front['normal_xy']>=math.cos(.5))

    def try_position_capture(self,grid,pose,target,t):
        if self.actual_target is None or not self.actual_target.confirmed(t):return False
        if not self.support_semantically_associated(t):return False
        if self.boundary_front is not None and (not self.boundary_front.get('raw_C1_plane_refined')
                or not 0.<=t-self.boundary_front.get('planning_plane_time_s',-1e6)<=.15):return False
        return super().try_position_capture(grid,pose,target,t)

    def step(self,grid,geometry,target,t):
        self.actual_target=target;hint=target.pursuit(t);available=target.confirmed(t) or hint is not None
        previous=self.pursuit_active;self.pursuit_active=available
        if available and not previous:
            self.pursuit_transitions+=1
            self.goal=self.plan_start=None;self.controller.reset()
            self._recovery_until=-1.
        if not available and self.axis_anchor is not None and self.axis_anchor.get('source')=='observed_C1_support_edge_axis_intersection':
            self.axis_anchor=self.boundary_front=self.boundary_selection=None
            self.goal=self.plan_start=None
        if not available:return super().step(grid,geometry,target,t)
        transform=geometry.map_from_base;pose=np.r_[transform[:2,3],math.atan2(transform[1,0],transform[0,0])]
        if geometry.tracked:self.prepare_support_front(grid,pose,target,hint,t,geometry=geometry)
        planning=PursuitTarget(target,hint,self.boundary_front)
        return super().step(grid,geometry,planning,t)

    def output(self,command,reason,info,*,failure=None,terminal=False):
        actual=self.actual_target
        info.update(metric_target_confirmed=bool(actual is not None and actual.confirmed(self.time_s)),
            planning_target_available=self.pursuit_active,target_directed_pursuit=self.pursuit_active,
            pursuit_transitions=self.pursuit_transitions,target_reobservation_transits=self.target_view_transits,
            target_reobservation_goal=self.using_target_view,
            support_boundary_selected=self.boundary_front is not None,
            support_boundary_front=({k:v.tolist() if hasattr(v,'tolist') else v for k,v in self.boundary_front.items()}
                if self.boundary_front is not None else None),
            pursuit_is_not_arrival_confirmation=True)
        info['target_confirmed']=info['metric_target_confirmed']
        result=super().output(command,reason,info,failure=failure,terminal=terminal)
        if self.boundary_front is not None:
            result['controller_state']['arrival_geometry_source']='verified_semantic_axis_observed_C1_support_and_fresh_SAM'
        return result
