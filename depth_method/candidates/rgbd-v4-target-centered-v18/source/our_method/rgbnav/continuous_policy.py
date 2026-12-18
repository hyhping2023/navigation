"""Scene-independent online map and continuous goal navigation policy."""
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from .actions import action_label
from .world_map import WorldMap
from .targets import TargetMemory
from .frontier_planner import FrontierNavigator


class ContinuousPolicy:
    def __init__(self,config,geometry,perception,semantics,diagnostics=None):
        self.config,self.geometry,self.perception,self.semantics=config,geometry,perception,semantics
        if config.get("implementation") in ("our_method_rgb_v5", "our_method_rgb_v6"):
            from .curvature_map import CurvatureMap
            from .curvature_targets import BearingLandmark
            from .curvature_navigator import CurvatureNavigator
            if config.get('waypoints',{}).get('enabled',False):
                from .waypoint_navigator import WaypointNavigator
                CurvatureNavigator=WaypointNavigator
            if config.get('front_alignment',{}).get('enabled',False):
                from .front_targets import FrontLandmark
                from .front_navigator import FrontAxisNavigator
                BearingLandmark=FrontLandmark
                CurvatureNavigator=FrontAxisNavigator
                if config.get('hierarchical',{}).get('enabled'):
                    from .hierarchical_navigator import HierarchicalNavigator
                    CurvatureNavigator=HierarchicalNavigator
            if config.get("implementation")=="our_method_rgb_v6":
                from .online_map import OnlineMap
                from .v6_navigator import V6Navigator
                CurvatureMap,CurvatureNavigator=OnlineMap,V6Navigator
                if config.get('active_exploration',{}).get('enabled'):
                    from .v61_navigator import V61Navigator
                    CurvatureNavigator=V61Navigator
                if config.get('forward_navigation',{}).get('enabled'):
                    from .v71_navigator import V71Navigator
                    CurvatureNavigator=V71Navigator
                    if config.get('axis_docking', {}).get('enabled'):
                        from .v72_navigator import V72Navigator
                        CurvatureNavigator=V72Navigator
                        if config.get('boundary_docking',{}).get('enabled'):
                            from .v73_navigator import V73Navigator
                            CurvatureNavigator=V73Navigator
                            if config.get('continuous_docking',{}).get('enabled'):
                                from .v74_navigator import V74Navigator
                                CurvatureNavigator=V74Navigator
                            if config.get('metric_front',{}).get('enabled'):
                                from .metric_targets import MetricFrontLandmark
                                from .v75_navigator import V75Navigator
                                BearingLandmark=MetricFrontLandmark
                                CurvatureNavigator=V75Navigator
                                if config.get('docking_transitions',{}).get('enabled'):
                                    from .v75_transitions import V75TransitionsNavigator
                                    CurvatureNavigator=V75TransitionsNavigator
                                    if config.get('inspection_observation',{}).get('enabled'):
                                        from .v75_inspection import V75InspectionNavigator
                                        CurvatureNavigator=V75InspectionNavigator
                                        if config.get('task_recovery',{}).get('enabled'):
                                            from .v75_task_recovery import V75TaskRecoveryNavigator
                                            CurvatureNavigator=V75TaskRecoveryNavigator
                                            if config.get('late_station_approach',{}).get('enabled'):
                                                from .v75_late_station import V75LateStationNavigator
                                                CurvatureNavigator=V75LateStationNavigator
                if config.get('practical_motion',{}).get('enabled'):
                    from .practical_navigator import PracticalNavigator
                    CurvatureNavigator=PracticalNavigator
                if config.get('geometry',{}).get('backend')=='laser_icp':
                    from .laser_bearing_targets import LaserBearingLandmark
                    BearingLandmark=LaserBearingLandmark
            self.grid,self.target,self.navigator=CurvatureMap(config),BearingLandmark(config),CurvatureNavigator(config)
            if config.get('lidar',{}).get('enabled'):
                from .lidar_map import LidarMap
                self.grid=LidarMap(config)
        elif config.get("implementation")=="our_method_rgb_v4":
            from .robust_map import RobustMap
            from .landmarks import LandmarkMemory
            from .lattice_navigator import LatticeNavigator
            self.grid,self.target,self.navigator=RobustMap(config),LandmarkMemory(config),LatticeNavigator(config)
        else:
            self.grid,self.target,self.navigator=WorldMap(config),TargetMemory(config),FrontierNavigator(config)
        self.diagnostics=Path(diagnostics) if diagnostics else None
        self.episode=0;self.category=None;self.last_perception_yaw=None
        self.front_tracker=None
        if config.get('metric_front',{}).get('enabled'):
            from .metric_front import MetricFrontTracker
            self.front_tracker=MetricFrontTracker(config)
        self.background=None
        if config.get("implementation") in ("our_method_rgb_v5", "our_method_rgb_v6") and config["curvature"].get("async_target_updates",False):
            from .background_perception import BackgroundPerception
            self.background=BackgroundPerception(perception,semantics)

    def reset(self,category):
        if not isinstance(category,str) or not category.strip():raise ValueError("A target category is required")
        if self.background is not None:self.background.reset()
        if hasattr(self.perception,'reset_episode'):self.perception.reset_episode()
        self.category=category.strip()
        self.geometry.reset();self.grid.reset();self.target.reset();self.navigator.reset()
        if self.front_tracker is not None:self.front_tracker.reset()
        self.navigator.category=self.category
        self.frame=0;self.last_time=-1.;self.last_perception=-1e6;self.last_semantic=-1e6
        self.last_perception_yaw=None
        self.episode+=1
        result={"ready":True,"config_sha256":hashlib.sha256(json.dumps(self.config,sort_keys=True).encode()).hexdigest(),
                "control_protocol":self.config["action_contract"]}
        if self.config.get('practical_motion',{}).get('enabled'):
            result['command_epoch']=self.navigator.command_epoch
        return result

    def station_tracking_hint(self,geometry,time_s):
        nav=self.navigator
        captured=bool(getattr(nav,'region_captured',False))
        reserved=bool(self.config.get('station_perception',{}).get('reserved_parking_tracking')
            and getattr(nav,'parking',False) and getattr(nav,'plan_complete',False)
            and getattr(nav,'station_phase',None)=='observe'
            and not getattr(nav,'using_target_view',False)
            and getattr(nav,'exit_failure',None) is None
            and getattr(nav,'emergency_brake_started',None) is None)
        if reserved and not captured:
            # Perception runs before navigator.step. Advance the same actuator
            # estimate to today's observation before admitting the new branch.
            # Detection itself cannot grant arrival; its current image/pose
            # still has to pass the unchanged stationary geometry ledger.
            from .laser_front import laser_pose_quality
            nav.update_actuator_velocity(time_s)
            velocity=np.asarray(nav.safety_velocity)
            reserved=bool(np.isfinite(velocity).all() and np.max(abs(velocity))<=.005
                and laser_pose_quality(geometry,time_s,self.config['axis_docking']))
        if (not (captured or reserved) or not hasattr(self.perception,'detect_tracked')
                or not hasattr(self.target,'tracking_hint')):
            return False,None
        front=(nav.tracking_front(geometry,time_s) if hasattr(nav,'tracking_front')
            else getattr(nav,'laser_front',None))
        return True,self.target.tracking_hint(geometry,time_s,front)

    def step(self,observation):
        if self.category is None or observation.time_s<=self.last_time:raise ValueError("Reset and increasing timestamps required")
        self.last_time=observation.time_s
        started=time.perf_counter();geometry=self.geometry.step(observation)
        geometry_wall=time.perf_counter()-started
        ran=False;detections=[];semantic_scores=None;background_info=None;capture_mode=None;capture_trigger=None
        if geometry.tracked:
            self.grid.update(geometry,observation.time_s)
            target_geometry=geometry
            if self.config.get('implementation')=='our_method_rgb_v6':
                from .online_map import trusted_target_geometry
                target_geometry=trusted_target_geometry(geometry,self.config['online_mapping'],self.grid.depth_quality)
            background_mode=self.background is not None and (self.target.confirmed(observation.time_s)
                or self.config['perception'].get('async_search',False))
            if self.background is not None:
                consumed=self.background.consume(self.target,self.grid,observation.time_s,self.config["curvature"]["maximum_perception_age_s"])
                if consumed is not None:
                    detections=consumed["detections"];semantic_scores=consumed["semantic_scores"];ran=consumed["detection_ran"]
                    background_info={k:v for k,v in consumed.items() if k not in ("detections","semantic_scores")}
            from .perception_schedule import detection_due
            yaw=math.atan2(geometry.map_from_base[1,0],geometry.map_from_base[0,0])
            detect_due=detection_due(self.config['perception'],observation.time_s,self.last_perception,yaw,
                getattr(self,'last_perception_yaw',None))
            due_reason=('period' if observation.time_s-self.last_perception>=self.config['perception']['period_s']-1e-8
                else 'angular_coverage')
            semantic_due=observation.time_s-self.last_semantic>=self.config["semantics"]["period_s"]-1e-8
            station_recheck=(hasattr(self.navigator,'station_detection_due') and self.navigator.station_detection_due(observation.time_s))
            if station_recheck:
                # Station checks must use an image captured after braking and
                # facing the target. Drain/discard an older background result
                # before touching the detector from the foreground thread.
                if self.background is not None:self.background.reset()
                tracking,hint=self.station_tracking_hint(target_geometry,observation.time_s)
                if tracking:
                    detections=self.perception.detect_tracked(observation.rgb,self.category,hint)
                else:detections=self.perception.detect(observation.rgb,self.category)
                self.target.update(detections,target_geometry,observation.time_s)
                self.last_perception=observation.time_s;self.last_perception_yaw=yaw;ran=True
                capture_mode='synchronous_station';capture_trigger='current_stopped_image'
                self.navigator.record_station_detection(observation.time_s,len(detections),
                    accepted=self.target.accepted_for_station(observation.time_s) if hasattr(self.target,'accepted_for_station') else self.target.last_seen==observation.time_s)
            elif background_mode:
                if (detect_due or semantic_due) and self.background.submit(observation,target_geometry,self.category,self.grid,detect=detect_due,semantic=semantic_due):
                    if detect_due:
                        self.last_perception=observation.time_s;self.last_perception_yaw=yaw
                        capture_mode='background';capture_trigger=due_reason
                    if semantic_due:self.last_semantic=observation.time_s
            elif detect_due:
                detections=self.perception.detect(observation.rgb,self.category)
                self.target.update(detections,target_geometry,observation.time_s)
                self.last_perception=observation.time_s;self.last_perception_yaw=yaw;ran=True
                capture_mode='synchronous';capture_trigger=due_reason
            if not background_mode and semantic_due:
                semantic_scores=self.semantics.score(observation.rgb,self.category)
                self.grid.add_semantics(semantic_scores,source_time=observation.time_s)
                self.last_semantic=observation.time_s
        elif hasattr(self.grid,'invalidate_current_observation'):
            self.grid.invalidate_current_observation(observation.time_s)
        if (geometry.tracked and hasattr(self.target,'depth_map_estimate')
                and hasattr(self.grid,'set_target_estimate')):
            self.grid.set_target_estimate(self.target.depth_map_estimate(observation.time_s))
        if self.front_tracker is not None:
            self.front_tracker.step(observation,geometry,self.target)
        result=self.navigator.step(self.grid,geometry,self.target,observation.time_s)
        action=action_label(result["command_vw"],result["terminal"])
        result.update(action_id=int(action),action=action.name,action_label_is_telemetry_only=True,
            tracked=geometry.tracked,inliers=geometry.inliers,geometry_source=geometry.source,
            geometry_wall_s=geometry_wall,mapping_state=self.grid.stats,target_state=self.target.diagnostics(observation.time_s),
            detection_ran=ran,detection_count=len(detections),
            perception_capture_mode=capture_mode,perception_capture_trigger=capture_trigger,
            perception_capture_time_s=observation.time_s if capture_mode is not None else None,
            semantic_detection_count=sum(not d.get('tracking_only') for d in detections),
            tracked_target_mask_count=sum(bool(d.get('tracking_only')) for d in detections),
            semantic_scores=semantic_scores.tolist() if semantic_scores is not None else None,
            semantic_value_kind="BLIP2 cosine relevance, not calibrated target probability",
            latency_wall_s=time.perf_counter()-started,oracle_used_for_control=False,sensor_depth_enabled=False)
        target_depth_enabled=bool(self.config.get('target_depth',{}).get('enabled'))
        result['rgb_depth_estimation_enabled']=(self.config.get('geometry',{}).get('depth_provider')!='disabled' or target_depth_enabled)
        if target_depth_enabled:
            result.update(rgb_depth_scope='SAM_positive_target_only',rgb_depth_used_for_occupancy=False,
                target_depth_model_calls=getattr(self.perception,'depth_calls',0),
                target_depth_last_model_call=getattr(self.perception,'last_call',None))
        if self.front_tracker is not None:result['metric_front_tracker']=dict(self.front_tracker.stats)
        if self.config.get('lidar',{}).get('enabled'):
            result.update(lidar_enabled=True,occupancy_source=self.grid.stats.get('occupancy_source','physx_c1_laser_only'),
                lidar_pose=geometry.lidar_diagnostics)
        if self.background is not None:
            result.update(background_perception=background_info,
                          background_perception_pending=self.background.future is not None)
        if self.diagnostics:
            folder=self.diagnostics/f"episode_{self.episode:03d}_{self.category}"
            folder.mkdir(parents=True,exist_ok=True)
            arrays=self.grid.snapshot()
            if hasattr(self.target,'visual_snapshot'):
                arrays.update(self.target.visual_snapshot())
            if self.front_tracker is not None:
                arrays.update(self.navigator.metric_snapshot(self.target))
            arrays.update(map_from_base=geometry.map_from_base,depth_m=geometry.depth_m,
                observation_time_s=np.array(observation.time_s),
                mask=(getattr(self.target,'visual_mask',None) if getattr(self.target,'visual_last_seen',None)==observation.time_s
                    else self.target.last_mask if ran and self.target.last_seen==observation.time_s else np.zeros(observation.rgb.shape[:2],bool)),
                path_xy=self.navigator.path)
            if self.config.get('lidar',{}).get('enabled'):
                arrays.update(lidar_points=geometry.lidar_points,lidar_time_s=np.array(geometry.lidar_time_s))
            if hasattr(self.navigator,"path_se2"):
                arrays["path_se2"]=self.navigator.path_se2
            if hasattr(self.navigator,"controller_preview"):
                arrays["controller_preview"]=self.navigator.controller_preview
            np.savez_compressed(folder/f"frame_{self.frame:06d}.npz",**arrays)
            with (folder/"predictions.jsonl").open("a") as stream:
                stream.write(json.dumps({"frame":self.frame,"time_s":observation.time_s,**result},allow_nan=False)+"\n")
        self.frame+=1
        return result
