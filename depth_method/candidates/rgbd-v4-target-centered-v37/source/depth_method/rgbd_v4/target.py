"""One target identity; measurements retain their actual RGB-D source and pose."""
import math
import numpy as np
from rgbdnav.contracts import base_from_optical, transform


def world_points(points, pose):
    c,s=math.cos(pose[2]),math.sin(pose[2])
    out=np.asarray(points,float).copy()
    out[:,:2]=out[:,:2]@np.array([[c,s],[-s,c]])+pose[:2]
    return out


def base_points(points, pose):
    c,s=math.cos(pose[2]),math.sin(pose[2])
    out=np.asarray(points,float).copy()
    out[:,:2]=(out[:,:2]-pose[:2])@np.array([[c,-s],[s,c]])
    return out


def mask_bounds(mask):
    y,x=np.nonzero(mask)
    if not len(x):return None
    h,w=mask.shape
    crop=dict(left=bool(mask[:,0].any()),right=bool(mask[:,-1].any()),
              top=bool(mask[0].any()),bottom=bool(mask[-1].any()))
    # Midpoint of robust horizontal extents is less sensitive to an asymmetric
    # mask interior than its pixel-area centroid. Crop status is kept separate.
    lo,hi=np.quantile(x,[.02,.98])
    return dict(center_x=float((lo+hi+1)/(2*w)),center_y=float(np.median(y)),bounds=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
                crop=crop,horizontal_complete=not(crop['left'] or crop['right']))


class TargetTrack:
    def __init__(self,config,category,adapter,odometry):
        self.config=config;self.category=category;self.adapter=adapter;self.odometry=odometry
        self.p=config['development']['stage2_navigation']['v4']
        self.extrinsic=base_from_optical(config['camera'])
        self.rgb_from_base=adapter.rgb_from_depth@np.linalg.inv(self.extrinsic)
        self.fix=None;self.source=None;self.last_sequence=-1;self.complete_anchor=False
        self.mask_center=None;self.association_diagnostics={};self.rejections=[]
        self.endpoint_obstacle_count=None

    def center(self):
        if self.source is None:return None
        source_pose=self.odometry.source_pose(self.source['anchor'],self.source['pose'])
        return world_points(self.source['point'][None,:],source_pose)[0]

    def _accept_center_step(self,frame,pose,center,bounds,separation):
        if separation<=self.p['maximum_target_center_step_m']:return True
        self.association_diagnostics=dict(sequence=frame.sequence,accepted=False,
            reason='target_measurement_jump',distance_m=separation)
        return False

    def update_native(self,frame,pose,detections,anchor=None,source_pose=None):
        if frame.sequence<=self.last_sequence:return False
        self.last_sequence=frame.sequence
        _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        base=transform(cloud,self.extrinsic);options=[]
        previous=self.center()
        for detection in detections:
            mask=np.asarray(detection.get('mask'),bool);score=float(detection.get('score',0.))
            if (mask.shape!=frame.rgb.shape[:2] or not math.isfinite(score) or
                    score<self.config['perception']['threshold'] or mask.sum()<self.config['perception']['min_mask_pixels']):continue
            bounds=mask_bounds(mask)
            selected=ids[mask[pixels[:,1],pixels[:,0]]]
            points=base[selected];points=points[np.isfinite(points).all(axis=1)]
            if len(points)<self.p['minimum_depth_points']:continue
            evidence=detection.get('identity_evidence')
            if evidence is not None:
                part=np.asarray(detection.get('identity_part_mask',[]),bool)
                enabled=self.config['development']['stage2_navigation']['semantic_experiment']['sink_parts']['enabled']
                if (self.category!='sink' or not enabled or evidence.get('method')!='sink_faucet_basin_pair_v1'
                        or part.shape!=mask.shape):continue
                part_ids=ids[part[pixels[:,1],pixels[:,0]]]
                if len(part_ids)<6:continue
                delta=np.median(base[part_ids],axis=0)-np.median(points,axis=0)
                if not (np.linalg.norm(delta[:2])<=.6 and .08<=delta[2]<=.65):continue
            # Keep the central depth cluster, excluding background seen around
            # a thin mask. This estimate guides approach, never map clearing.
            median=np.median(points,axis=0)
            distance=np.linalg.norm(points[:,:2]-median[:2],axis=1)
            cluster=points[distance<=max(.08,float(np.quantile(distance,.75)))]
            if len(cluster)<self.p['minimum_depth_points']:continue
            # Use the actual mask's image centre for aiming, with depth only
            # providing range along that calibrated ray. A biased world extent
            # centre must not replace what is visibly centred in this RGB.
            rgb=transform(cluster,self.rgb_from_base)
            z=float(np.median(rgb[:,2]));k=self.adapter.kr
            u=bounds['center_x']*mask.shape[1]-.5;v=bounds['center_y']
            optical=np.array([(u+.5-k[0,2])*z/k[0,0],(v+.5-k[1,2])*z/k[1,1],z])
            measured=transform(optical[None,:],np.linalg.inv(self.rgb_from_base))[0]
            candidate=world_points(measured[None,:],pose)[0]
            separation=0. if previous is None else float(np.linalg.norm(candidate[:2]-previous[:2]))
            if previous is not None and separation>self.p['instance_association_radius_m']:
                self.rejections.append(dict(sequence=frame.sequence,reason='different_instance',distance_m=separation));continue
            options.append((score-.5*separation,measured,candidate,bounds,len(cluster),score,cluster,points))
        if not options:
            self.association_diagnostics=dict(sequence=frame.sequence,accepted=False,reason='no_same_instance_metric_measurement')
            return False
        _,measured,center,bounds,count,score,support,whole=max(options,key=lambda x:x[0])
        # A clipped mask retains the old centre. Its actual new source remains
        # visible in diagnostics but cannot refresh complete identity evidence.
        if previous is not None and not bounds['horizontal_complete']:
            self.association_diagnostics=dict(sequence=frame.sequence,accepted=False,reason='horizontal_crop_preserves_identity_center',**bounds)
            return False
        if previous is not None:
            separation=float(np.linalg.norm(center[:2]-previous[:2]))
            if not self._accept_center_step(frame,pose,center,bounds,separation):return False
        self.source=dict(anchor=int(self.odometry.anchor_id if anchor is None else anchor),
                         pose=np.asarray(pose if source_pose is None else source_pose,float).copy(),point=measured.copy())
        self.fix=dict(sequence=int(frame.sequence),time_s=float(frame.time_s),center=center,
            source_point_base=measured,score=score,depth_points=count,mask_center=bounds['center_x'],
            cropped=not bounds['horizontal_complete'],crop=bounds['crop'],
            horizontal_complete=bounds['horizontal_complete'],finite_surface_validated=False,
            category=self.category,source_kind='same_frame_mask_and_depth_no_surface_normal')
        self.complete_anchor=True;self.mask_center=bounds['center_x']
        self.association_diagnostics=dict(sequence=frame.sequence,accepted=True,depth_points=count,**bounds)
        if hasattr(self,'retain_mask_support'):
            self.retain_mask_support(whole,frame)
        if hasattr(self,'retain_support'):
            self.retain_support(support,frame)
        return True

    def confirmed(self,stamp):
        return bool(self.fix is not None and self.fix['horizontal_complete'] and 0<=stamp-self.fix['time_s']<=self.p['identity_source_age_s'])

    def goal(self):
        c=self.center()
        if c is None:return None
        return np.array([c[0],c[1],0.])

    def reanchor(self):
        if self.fix is not None:self.fix['center']=self.center()

    def live(self,pose,stamp):
        if self.fix is None:return dict(valid=False,reason='no_target')
        age=stamp-self.fix['time_s'];center=self.center()
        point=base_points(center[None,:],pose)[0]
        optical=transform(point[None,:],self.rgb_from_base)[0]
        k=self.adapter.kr;h=self.config['development']['rgb']['height'];w=self.config['development']['rgb']['width']
        if optical[2]<=0:return dict(valid=False,reason='target_behind_camera',source_sequence=self.fix['sequence'],source_age_s=age)
        uv=(k@optical)[:2]/optical[2]-.5
        rotation=np.linalg.inv(self.rgb_from_base)[:3,:3]
        ray=rotation@optical;central=rotation@np.array([0.,optical[1],optical[2]])
        aiming=math.atan2(ray[1],ray[0])-math.atan2(central[1],central[0])
        aiming=(aiming+math.pi)%(2*math.pi)-math.pi
        return dict(valid=bool(0<=age<=self.p['identity_source_age_s'] and 0<=uv[0]<w and 0<=uv[1]<h),
            reason='measured_target_reprojected_with_current_pose',source_sequence=self.fix['sequence'],
            source_time_s=self.fix['time_s'],source_age_s=age,horizontal_complete=self.fix['horizontal_complete'],
            center_x=float((uv[0]+.5)/w),center_error=float((uv[0]+.5)/w-.5),
            pixel=uv.tolist(),point_base=point.tolist(),center_world=center.tolist(),
            bearing_rad=float(math.atan2(point[1],point[0])),centering_yaw_error_rad=float(aiming))

    def diagnostics(self):
        return dict(identity_locked=self.fix is not None,category=self.category,
            source_sequence=None if self.fix is None else self.fix['sequence'],
            source_time_s=None if self.fix is None else self.fix['time_s'],
            association=self.association_diagnostics,rejections=self.rejections[-8:],
            full_geometry_required=False,surface_normal_required=False,free_space_authority=False)
