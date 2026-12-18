"""Replay metric RGB docking from original images, source masks and ICP poses.

This is a separate contract from historical single-height C1 arrival checks.
No CAD, sensor depth, reference endpoint or regenerated segmentation is used.
Reported planes/centers are not accepted as measurement evidence: tracked
pixels are replayed and triangulated before rebuilding the committed facade.
"""
import math
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from rgbnav.evaluation import read_json
from rgbnav.geometry import camera_intrinsics,base_from_camera
from rgbnav.laser_front import laser_pose_quality
from rgbnav.metric_front import MetricFrontMemory,SOURCE
from rgbnav.object_front import front_errors
from rgbnav.stereo_geometry import triangulate_matches,fit_vertical_front


ARRIVAL_SOURCE='verified_metric_RGB_facade_and_fresh_SAM'


class EvidenceError(ValueError):pass


def require(condition,reason):
    if not condition:raise EvidenceError(reason)


class MetricEvidenceReplay:
    def __init__(self,history,folder,config,*,rgb_folder=None):
        self.history=sorted(history,key=lambda r:r['time_s']);self.folder=Path(folder)
        self.config=config;self.settings=config['metric_front'];self.K=camera_intrinsics(config['camera'])
        self.by_time={r['time_s']:r for r in self.history};self.cache={};self.images={}
        if rgb_folder is None:
            root=self.folder.parent.parent;manifest=read_json(root/'manifest.json')
            index=int(self.folder.name.split('_')[1])-1
            rgb_folder=root/'episodes'/manifest['cases'][index]['id']/'rgb'
        self.rgb_folder=Path(rgb_folder)

    def data(self,stamp):
        require(stamp in self.by_time,'source_time_missing_from_original_observations')
        if stamp not in self.cache:
            row=self.by_time[stamp]
            with np.load(self.folder/f"frame_{row['frame']:06d}.npz") as z:
                names=('map_from_base','lidar_time_s','source_visual_valid','source_visual_time_s',
                    'source_visual_mask','source_visual_camera','mask')
                self.cache[stamp]={key:z[key].copy() for key in names if key in z}
        return self.cache[stamp]

    def camera(self,stamp):
        return self.data(stamp)['map_from_base']@base_from_camera(self.config['camera'])

    def pose_good(self,stamp):
        row=self.by_time[stamp];values=self.data(stamp)
        geometry=SimpleNamespace(tracked=row.get('tracked',False),
            lidar_time_s=float(values.get('lidar_time_s',-1e6)),
            lidar_diagnostics=row.get('lidar_pose',row.get('mapping_state',{}).get('laser_pose_matching',{})))
        return laser_pose_quality(geometry,stamp,self.config['axis_docking'])

    def gray(self,stamp):
        if stamp not in self.images:
            row=self.by_time[stamp]
            image=cv2.imread(str(self.rgb_folder/f"frame_{row['frame']:06d}.png"))
            require(image is not None,'original_RGB_missing')
            # Match runtime's RGB conversion, rather than imread grayscale's
            # different rounding on textured subpixel correspondences.
            self.images[stamp]=cv2.cvtColor(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),cv2.COLOR_RGB2GRAY)
        return self.images[stamp]

    def source_visual(self,stamp,mask,camera,deadline):
        require(stamp<=deadline,'future_source_visual')
        require(self.pose_good(stamp),'source_ICP_pose_unverified')
        require(np.allclose(camera,self.camera(stamp),rtol=0.,atol=1e-8),'source_camera_differs_from_original_pose')
        shape=(self.config['camera']['height'],self.config['camera']['width'])
        require(mask.shape==shape and mask.sum()>=self.config['perception']['min_mask_pixels'],'invalid_source_mask')
        for row in self.history:
            if row['time_s']>deadline:break
            visual=row.get('target_state',{})
            if visual.get('visual_last_seen_s')!=stamp or not visual.get('confirmed'):continue
            values=self.data(row['time_s'])
            if (bool(values.get('source_visual_valid',False))
                    and float(values['source_visual_time_s'])==stamp
                    and np.array_equal(values['source_visual_mask'],mask)
                    and np.allclose(values['source_visual_camera'],camera,rtol=0.,atol=1e-8)):
                require(visual.get('visual_association')!='causal_visual_prompt_track',
                    'tracking_mask_cannot_seed_metric_geometry_or_center')
                return visual.get('visual_association')
        raise EvidenceError('accepted_original_source_mask_not_available_causally')

    def matches(self,source,measurement,source_uv,measurement_uv,mask):
        require(source<measurement,'noncausal_stereo_pair')
        require(source_uv.shape==measurement_uv.shape and source_uv.ndim==2
            and source_uv.shape[1]==2 and 30<=len(source_uv)<=self.settings['max_features'], 'invalid_match_arrays')
        require(np.isfinite(source_uv).all() and np.isfinite(measurement_uv).all(),'nonfinite_match_arrays')
        vv,uu=np.nonzero(mask);width=int(np.ptp(uu));roi=np.zeros(mask.shape,np.uint8)
        roi[int(vv.min()+np.ptp(vv)*.45):,max(0,int(uu.min())-width//5):min(roi.shape[1],int(uu.max())+width//5+1)]=255
        features=cv2.goodFeaturesToTrack(self.gray(source),self.settings['max_features'],.003,3,mask=roi,blockSize=5)
        require(features is not None,'original_source_has_no_features')
        distance=np.linalg.norm(source_uv[:,None]-features.reshape(1,-1,2),axis=2).min(axis=1)
        require((distance<.01).all(),'source_pixels_not_original_detected_features')
        previous=self.gray(source);current=source_uv.reshape(-1,1,2).astype(np.float32)
        for stamp in sorted(t for t in self.by_time if source<t<=measurement):
            require(self.by_time[stamp].get('tracked'),'tracking_gap_inside_stereo_pair')
            image=self.gray(stamp)
            nxt,valid,error=cv2.calcOpticalFlowPyrLK(previous,image,current,None,winSize=(31,31),maxLevel=4)
            back,bvalid,_=cv2.calcOpticalFlowPyrLK(image,previous,nxt,None,winSize=(31,31),maxLevel=4)
            require(valid.all() and bvalid.all() and (error<25.).all()
                and (np.linalg.norm(back-current,axis=2)<1.).all(),'original_pixel_track_failed')
            require(np.isfinite(nxt).all() and (nxt[:,:,0]>=0).all() and (nxt[:,:,0]<image.shape[1]).all()
                and (nxt[:,:,1]>=0).all() and (nxt[:,:,1]<image.shape[0]).all(),'pixel_track_left_original_RGB')
            previous=image;current=nxt
        require(np.max(np.linalg.norm(current.reshape(-1,2)-measurement_uv,axis=1))<.05,
            'saved_matches_differ_from_original_RGB_replay')

    def front(self,values,arrival_time):
        count=int(values.get('metric_front_evidence_count',0));s=self.settings
        if s.get('center_estimator')=='projected_world_extent':
            require(str(values.get('metric_front_center_estimator',''))=='projected_world_extent',
                'metric_center_estimator_certificate_missing_or_mismatched')
        require(s['independent_sources']<=count<=s.get('max_consensus_sources',5),'missing_independent_metric_sources')
        memory=MetricFrontMemory(self.config);evidence_records=[]
        for index in range(count):
            p=f'metric_front_evidence_{index}_'
            source=float(values[p+'source_time_s']);measurement=float(values[p+'measurement_time_s'])
            require(0.<=arrival_time-measurement<=s['memory_s'],'metric_geometry_expired_or_future')
            ca=values[p+'source_camera'];cb=values[p+'measurement_camera'];mask=values[p+'source_mask'].astype(bool)
            self.source_visual(source,mask,ca,measurement)
            require(self.pose_good(measurement),'measurement_ICP_pose_unverified')
            require(np.allclose(cb,self.camera(measurement),rtol=0.,atol=1e-8),'measurement_camera_differs_from_original_pose')
            baseline=float(np.linalg.norm(ca[:3,3]-cb[:3,3]))
            require(s['min_baseline_m']<=baseline<=s['max_baseline_m'],'invalid_metric_baseline')
            aa=values[p+'source_uv'];bb=values[p+'measurement_uv']
            self.matches(source,measurement,aa,bb,mask)
            points,quality=triangulate_matches(aa,bb,ca,cb,self.K)
            seed=dict(center_xy=values[p+'seed_center_xy'],normal_xy=values[p+'seed_normal_xy'])
            require(np.isfinite(seed['center_xy']).all() and abs(np.linalg.norm(seed['normal_xy'])-1.)<1e-6,'invalid_association_prior')
            plane=fit_vertical_front(points,seed,height_max=s['height_max_m'])
            require(plane is not None,'original_RGB_does_not_support_facade')
            memory.add_proposal(dict(source_time_s=source,measurement_time_s=measurement,source_camera=ca,
                measurement_camera=cb,source_mask=mask,source_uv=aa,measurement_uv=bb,seed=seed,
                plane=plane,quality=quality,baseline_m=baseline))
            evidence_records.append(dict(source_time_s=source,measurement_time_s=measurement,
                triangulated_points=quality['triangulated_points'],plane_points=plane['points'],baseline_m=baseline))
        center_count=int(values.get('metric_front_center_count',0))
        require(2<=center_count<=3,'missing_full_frontal_center_views')
        for index in sorted(range(center_count),key=lambda i:float(values[f'metric_front_center_{i}_time_s'])):
            p=f'metric_front_center_{index}_';stamp=float(values[p+'time_s'])
            mask=values[p+'mask'].astype(bool);camera=values[p+'camera']
            kind=self.source_visual(stamp,mask,camera,arrival_time)
            memory.add_visual(mask,camera,stamp,kind)
        front=memory.estimate(arrival_time,visual_stamp=arrival_time,confirmed=True,pose_good=True)
        require(front is not None and front['geometry_ready'] and front['center_complete'],
            'original_views_do_not_confirm_metric_plane_and_center')
        require(len(memory.selected)==count,'reported_consensus_contains_inconsistent_or_correlated_sources')
        return front,evidence_records


def check_metric_arrival(row,history,folder,config):
    records=[];state=row['controller_state']
    try:
        require(config.get('metric_front',{}).get('enabled') and state.get('arrival_geometry_source')==ARRIVAL_SOURCE,
            'metric_contract_not_declared')
        require(row['target_state'].get('confirmed') and state.get('goal_role')=='precision'
            and state.get('docking_goal_refined') and not row.get('failure'),'arrival_intent_unverified')
        require(min(config['axis_docking']['standoffs_m'])-1e-8<=state.get('selected_standoff_m',-1.)
            <=max(config['axis_docking']['standoffs_m'])+1e-8,'arrival_standoff_outside_original_docking_region')
        require(np.max(np.abs(state.get('safety_previous_velocity_vw',[100,100])))<=.005
            and np.max(np.abs(row['command_vw']))<=1e-9,'arrival_command_or_actuator_not_stopped')
        replay=MetricEvidenceReplay([r for r in history if r['time_s']<=row['time_s']],folder,config)
        with np.load(Path(folder)/f"frame_{row['frame']:06d}.npz") as z:
            front,evidence=replay.front(z,row['time_s'])
            certificate=str(z['metric_front_certificate_id'])
        declared=state.get('metric_front_confirmation') or {}
        require(certificate==declared.get('metric_certificate_id'),'uncommitted_metric_certificate')
        require(np.allclose(front['center_xy'],declared.get('center_xy',[100,100]),rtol=0.,atol=1e-6)
            and np.allclose(front['normal_xy'],declared.get('normal_xy',[100,100]),rtol=0.,atol=1e-6),
            'reported_arrival_geometry_differs_from_independent_reconstruction')
        checks=sorted({t for t,n in zip(state.get('station_detection_times_s',[]),state.get('station_detection_counts',[])) if n})
        require(len(checks)>=2 and 0.<=row['time_s']-max(checks)<.6,'missing_distinct_fresh_station_checks')
        for stamp in checks:
            require(stamp in replay.by_time,'station_observation_missing')
            r=replay.by_time[stamp];s=r['controller_state'];visual=r['target_state'];data=replay.data(stamp)
            require(replay.pose_good(stamp),'current_station_ICP_pose_unverified')
            require(visual.get('confirmed') and visual.get('visual_last_seen_s')==stamp and r.get('detection_ran')
                and bool(data.get('source_visual_valid',False)) and float(data['source_visual_time_s'])==stamp
                and np.array_equal(data['mask'],data['source_visual_mask'])
                and data['mask'].sum()>=config['perception']['min_mask_pixels']
                and np.max(np.abs(s.get('safety_previous_velocity_vw',[100,100])))<=.005
                and np.max(np.abs(r['command_vw']))<=1e-9,'station_not_stopped_with_fresh_original_mask')
            require(np.allclose(data['source_visual_camera'],replay.camera(stamp),rtol=0.,atol=1e-8),
                'station_mask_camera_mismatch')
            require((s.get('metric_front_confirmation') or {}).get('metric_certificate_id')==certificate,
                'metric_station_certificate_changed_during_confirmation')
            if visual.get('visual_association')=='causal_visual_prompt_track':
                seed=visual.get('semantic_tracking_seed_time_s');seed_row=replay.by_time.get(seed)
                require(seed_row is not None and seed_row['target_state'].get('confirmed')
                    and 0.<=stamp-seed<=config['axis_docking']['tracking_seed_memory_s']
                    and r.get('tracked_target_mask_count',0)>0,'station_tracking_seed_unverified')
            else:require(r.get('semantic_detection_count',r.get('detection_count',0))>0,'station_semantic_detection_missing')
            require(front['metric_measurement_time_s']<=stamp
                and max(front['metric_center_source_times_s'])<=stamp,'station_check_precedes_geometry_evidence')
            base=data['map_from_base'];pose=np.r_[base[:2,3],math.atan2(base[1,0],base[0,0])]
            error=front_errors(front,pose,state['selected_standoff_m']);f=config['front_alignment']
            require(error['standoff_m']>0. and abs(error['lateral_m'])<=f['lateral_tolerance_m']+1e-8
                and abs(error['distance_error_m'])<=f['distance_tolerance_m']+1e-8
                and abs(error['heading_error_rad'])<=f['heading_tolerance_rad']
                and abs(error['center_bearing_error_rad'])<.07,'independently_reconstructed_station_pose_outside_tolerance')
            records.append(dict(time_s=stamp,frame=r['frame'],fresh_image=True,
                measured_metric_geometry_valid=True,errors=error,geometry_sources=evidence))
        return True,records
    except (EvidenceError,KeyError,ValueError,OSError) as error:
        records.append(dict(passed=False,reason=str(error)))
        return False,records
