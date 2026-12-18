"""V7: navigation occupancy receives only measured laser rays, never RGB depth."""
import math
import numpy as np
from .online_map import OnlineMap,depth_reliability
from .lidar_contracts import base_points


class LidarMap(OnlineMap):
    FIELDS=OnlineMap.FIELDS+('rgb_height_occupied',)

    def reset(self):
        super().reset()
        self.rgb_height_last_update=-1e6
        self.target_estimate=None
        self.rgb_height_memory=None
        if self.config.get('rgb_height_guard',{}).get('enabled'):
            from .rgb_height_guard import LowObstacleMemory
            if self.config['rgb_height_guard'].get('translation_confirmation'):
                from .translated_height_guard import TranslatedLowObstacleMemory
                LowObstacleMemory=TranslatedLowObstacleMemory
            self.rgb_height_memory=LowObstacleMemory(self.config)
        self.ray_refinement=None
        if self.config.get('ray_refinement',{}).get('enabled'):
            from .ray_refinement import RayRefinement
            self.ray_refinement=RayRefinement(self.config)

    def layers(self):
        known,occupied=super().layers()
        if self.config.get('rgb_height_guard',{}).get('enabled'):
            extra=self.rgb_height_occupied>0.
            return known|extra,occupied|extra
        return known,occupied

    def invalidate_current_observation(self,time_s):
        # A lost pose cannot keep permission from the previous frame's raw
        # rays. Persistent occupancy is retained, and no new free evidence is
        # integrated until a tracked observation arrives again.
        if self.ray_refinement is not None:
            self.ray_refinement.current=None
            self.stats['ray_query_refinement']=dict(active=False,
                reason='untracked_current_observation',observation_time_s=float(time_s),
                independent_history_views=len(self.ray_refinement.history),
                occupied_cells_unchanged=True,footprint_margin_unchanged=True,
                RGB_height_veto_preserved=True,full_height_coverage=False)

    def update(self,geometry,time_s):
        if not geometry.tracked:raise ValueError('Untracked scan cannot update map')
        if self.revision and time_s<=self.time:raise ValueError('Map requires increasing timestamps')
        if not 0<=time_s-geometry.lidar_time_s<=.15:raise ValueError('Stale scan rejected')
        local,self_returns=base_points(geometry.lidar_points,self.config)
        base=geometry.map_from_base;pose=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
        transform=base[:2,:2];offset=np.asarray(self.config['lidar']['base_from_lidar_translation_m'])
        origin=base[:2,3]+offset[:2]@transform.T
        world=local[:,:2]@transform.T+base[:2,3]
        delta=world-origin;distance=np.linalg.norm(delta,axis=1)
        direction=delta/np.maximum(distance[:,None],1e-8)
        maximum=self.config['lidar']['mapping_range_m'];error=self.config['lidar']['measurement_bound_m']
        limit=np.minimum(np.maximum(0,distance-error-self.resolution),maximum)
        steps=np.arange(.025,maximum,self.resolution*.4)
        free=origin+direction[:,None,:]*steps[None,:,None]
        free=free[steps[None,:]<limit[:,None]]
        hit_mask=distance<=maximum
        interval=np.array([-error,0,error])
        hits=(world[hit_mask,None,:]+direction[hit_mask,None,:]*interval[None,:,None]).reshape(-1,2)
        evidence=self.integrate_evidence(free,hits,time_s,pose)
        # Only mark the physically occupied ego footprint as known, never carve
        # blind sectors, occluded rays or missing returns into free space.
        ego=self._indices(self.footprint(pose[:2],pose[2]));self.seen[tuple(ego.T)]=1.
        self.visits[tuple(self.cells(pose[:2]))]+=.1
        if self.config.get('geometry',{}).get('backend')=='laser_icp':
            self.depth_quality=np.zeros((self.config['camera']['height'],self.config['camera']['width']),np.float32)
        else:self.depth_quality=depth_reliability(geometry.depth_m,self.settings) # historical RGB target geometry
        self._semantic_samples=None
        if len(free):
            xyz=np.column_stack([free,np.full(len(free),offset[2])])
            camera=geometry.map_from_camera
            optical=(xyz-camera[:3,3])@camera[:3,:3]
            u=self.K[0,0]*optical[:,0]/np.maximum(optical[:,2],1e-8)+self.K[0,2]
            width=self.config['camera']['width'];visible=(optical[:,2]>.1)&(u>=0)&(u<width)
            samples=free[visible][::3];pixels=(u[visible]/width)[::3]
            if len(samples):self._semantic_samples=(self.cells(samples),pixels,np.ones(len(samples)))
        if self.previous_pose is not None:
            xy,yaw=self.previous_pose;self.travel+=float(np.linalg.norm(pose[:2]-xy))
            self.yaw_travel+=abs(math.atan2(math.sin(pose[2]-yaw),math.cos(pose[2]-yaw)))
        self.previous_pose=(pose[:2].copy(),pose[2])
        matched=geometry.lidar_diagnostics.get('accepted',False)
        self.uncertainty_m=.035 if matched else min(.16,.04+.15*self.travel)
        self.stats=dict(evidence,projected_points=len(local),floor_points=0,obstacle_points=int(hit_mask.sum()),
            observed_area_m2=float((self.seen>0).sum()*self.resolution**2),grid_shape=list(self.seen.shape),
            persistent_evidence=True,revisable_evidence=True,semantic_updates=self.semantic_updates,
            occupancy_source='physx_c1_laser_only',rgb_depth_used_for_occupancy=False,
            self_returns_masked=self_returns,laser_returns=len(local),laser_source_time_s=geometry.lidar_time_s,
            heuristic_pose_uncertainty_m=self.uncertainty_m,effective_obstacle_margin_m=self.motion_margin,
            scan_height_m=offset[2],height_coverage='single scan layer; not full-height clearance',
            laser_pose_matching=geometry.lidar_diagnostics)
        if self.rgb_height_memory is not None:
            if time_s-self.rgb_height_last_update>=self.config['rgb_height_guard']['update_period_s']-1e-8:
                self.rgb_height_memory.update(geometry,time_s)
                self.rgb_height_last_update=time_s
                self.rgb_height_occupied=self.rgb_height_memory.occupied_mask(self).astype(np.float32)
                self._distance=None
            self.stats.update(occupancy_source='C1_laser_with_RGB_low_obstacle_veto',
                rgb_depth_used_for_occupancy=True,rgb_height_guard=dict(self.rgb_height_memory.stats),
                rgb_height_occupied_cells=int((self.rgb_height_occupied>0.).sum()))
        if self.ray_refinement is not None:
            self.ray_refinement.update(geometry,time_s)
            self.stats['ray_query_refinement']=dict(
                active=self.ray_refinement.current is not None and self.ray_refinement.prior() is not None,
                independent_history_views=len(self.ray_refinement.history),
                occupied_cells_unchanged=True,footprint_margin_unchanged=True,
                RGB_height_veto_preserved=True,full_height_coverage=False)

    def set_target_estimate(self,estimate):
        if estimate is None:return
        stamp=float(estimate['source_time_s'])
        if self.target_estimate is not None and stamp<=self.target_estimate['source_time_s']:return
        point=np.asarray(estimate['point_map_xyz'][:2]);radius=2.*float(estimate['uncertainty_m'])
        self.ensure(np.array([point-radius,point+radius]))  # New cells stay unknown.
        self.target_estimate=dict(source_time_s=stamp,point_map_xyz=list(estimate['point_map_xyz']),
            uncertainty_m=float(estimate['uncertainty_m']),source='SAM_mask_depth_at_capture_C1_pose')
        self.stats['target_localization']=dict(self.target_estimate,occupancy_modified=False)

    def snapshot(self):
        result=super().snapshot()
        result['occupancy_from_lidar']=np.array(True)
        if self.target_estimate is not None:
            d=self.target_estimate;indices=np.indices(self.seen.shape).transpose(1,2,0);xy=self.xy(indices)
            radius=max(self.resolution,float(d['uncertainty_m']))
            score=np.exp(-np.sum((xy-np.asarray(d['point_map_xyz'][:2]))**2,axis=2)/(2.*radius**2))
            result['target_localization_score']=score.astype(np.float32)
            result['target_localization_source_time_s']=np.array(d['source_time_s'])
            result['target_localization_point_xyz']=np.asarray(d['point_map_xyz'])
        if self.rgb_height_memory is not None:
            records=list(self.rgb_height_memory.voxels.values())
            result['rgb_height_points_xyz']=np.array([r['xyz'] for r in records]).reshape(-1,3)
            result['rgb_height_point_votes']=np.array([r['positive_votes'] for r in records],np.int8)
            if self.config['rgb_height_guard'].get('translation_confirmation'):
                result['rgb_height_point_last_positive_s']=np.array([r['last_positive_s'] for r in records])
                result['rgb_height_point_positive_camera_xy']=np.array([r['positive_pose'] for r in records]).reshape(-1,2)
        if self.ray_refinement is not None:
            active=self.ray_refinement.current is not None
            result['ray_refinement_current_valid']=np.array(active)
            result['ray_refinement_history_times_s']=np.array(
                [view.time for view in self.ray_refinement.history] if active else [],float)
        return result
