"""Native dual-stream proxy and three-stage development with explicit spin prior.

The prior authorizes stationary startup rotation only. It is never map evidence.
No simulator pose, map, goal coordinates, or per-episode clearance flags enter
this module. Its calibration model is a declared nominal simulation proxy.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import uuid

import cv2
import numpy as np
from scipy.spatial import cKDTree

from rgbdnav.contracts import RGBDFrame, base_from_optical, pose_matrix, project_depth, transform, load_config
from rgbdnav.odometry import RGBDOdometry, Tracking
from rgbdnav.policy import DepthPolicy, ViewCoverage
from rgbdnav.planning import advance, wrap
from rgbdnav.targets import TargetTracker, vertical_plane
from rgbdnav.receiver import CameraReceiver
from rgbnav.motion_lease import leased_motion_safe
from .stationary_yaw import SurfaceSamplePyramid,register_stationary_yaw,register_stationary_depth_pair

ROOT=Path(__file__).resolve().parents[1]


def load_development(config_path=None):
    d=json.loads((Path(config_path) if config_path else ROOT/'config/femto_development_v1.json').read_text())
    s=d['startup']
    if (not s['initial_full_rotation_clearance_guaranteed_by_protocol'] or s['write_reservation_into_free_map'] or s['linear_motion_allowed']):
        raise ValueError('Clear-spin development requires an explicit rotation-only prior without free-map filling')
    if d['hardware_input_accepted']:raise ValueError('Nominal proxy is not a hardware calibration')
    c=load_config(ROOT/'config'/d['base_config'])
    camera=deepcopy(c['camera']); spec=d['depth']
    camera.update(width=spec['width'],height=spec['height'],
        K=[[spec['width']/(2*math.tan(math.radians(spec['hfov_deg']/2))),0,spec['width']/2],
           [0,spec['height']/(2*math.tan(math.radians(spec['vfov_deg']/2))),spec['height']/2],[0,0,1]],
        mount_position_base_m=d['nominal_optical_center_base_m'],pitch_down_deg=spec['pitch_down_deg'],
        depth_min_m=spec['min_m'],depth_max_m=spec['max_m'],calibration_status=d['sensor_model'])
    c['camera']=camera;c['mapping']['integration_max_depth_m']=spec['max_m']
    c['geometry'].update(min_inliers=20,min_feature_spread_fraction=.006)
    c['development']=d
    c['startup'].update(limit_s=d['startup']['maximum_s'])
    angular_limit=d.get('execution_angular_limit_rad_s',c['execution']['angular_speed_rad_s'])
    if not 0 < s['angular_speed_rad_s'] <= angular_limit <= c['geometry']['max_yaw_rate_rad_s']:
        raise ValueError('Startup speed must fit the execution and measured tracking limits')
    c['execution']['angular_speed_rad_s']=angular_limit
    travel_limit=d.get('travel_angular_speed_rad_s',.4)
    if not 0 < travel_limit <= angular_limit:raise ValueError('Invalid travel angular speed')
    return c


@dataclass(frozen=True)
class NativeFrame:
    rgb: np.ndarray
    depth_m: np.ndarray
    time_s: float
    rgb_time_s: float
    depth_time_s: float
    sequence: int
    motion_samples: tuple | None = None

    def validate(self,c):
        d=c['development'];r=d['rgb'];z=d['depth']
        if self.rgb.shape!=(r['height'],r['width'],3) or self.rgb.dtype!=np.uint8:raise ValueError('Expected native RGB stream')
        if self.depth_m.shape!=(z['height'],z['width']) or self.depth_m.dtype not in (np.float32,np.float64):raise ValueError('Expected native metric depth stream')
        stamps=[self.time_s,self.rgb_time_s,self.depth_time_s]
        if not all(math.isfinite(t) and t>=0 for t in stamps) or max(stamps)-min(stamps)>c['camera']['max_sync_error_s']+1e-9:raise ValueError('Invalid or unsynchronized streams')
        if not isinstance(self.sequence,int) or self.sequence<0:raise ValueError('Invalid sequence')
        if self.motion_samples is not None:
            settings=c['development']['stage2_navigation'].get('operable')
            if settings is None:raise ValueError('Inertial input requires an explicit sensor contract')
            from rgbd_v4.fusion import validate_samples
            validate_samples(self.motion_samples,self.time_s,settings)
        return self

    @classmethod
    def from_arrays(cls,packet,c):
        keys={'rgb','depth_m','time_s','rgb_time_s','depth_time_s','sequence'}
        if 'motion_samples' in packet and c['development']['stage2_navigation'].get('operable'):keys.add('motion_samples')
        if set(packet)!=keys:raise ValueError('Only registered sensor fields permitted; privileged inputs rejected')
        return cls(**packet).validate(c)


class NativeAdapter:
    def __init__(self,c):
        self.c=c;d=c['development'];r=d['rgb'];z=d['depth']
        self.kr=np.array([[r['width']/(2*math.tan(math.radians(r['hfov_deg']/2))),0,r['width']/2],
            [0,r['height']/(2*math.tan(math.radians(r['vfov_deg']/2))),r['height']/2],[0,0,1.]])
        rc=deepcopy(c['camera']);rc['pitch_down_deg']=r['pitch_down_deg']
        self.rgb_from_depth=np.linalg.inv(base_from_optical(rc))@base_from_optical(c['camera'])
        yy,xx=np.mgrid[:z['height'],:z['width']]
        self.circle=((xx+.5-z['width']/2)**2+(yy+.5-z['height']/2)**2)<=(z['width']/2)**2
        self.color_mask=None
        self.self_depth=np.load(ROOT/d['self_depth_template'])

    def project(self,frame):
        frame.validate(self.c);depth=frame.depth_m.copy();depth[~self.circle]=np.nan
        own=np.isfinite(self.self_depth)&np.isfinite(depth)&(np.abs(depth-self.self_depth)<=self.c['development']['self_depth_match_tolerance_m'])
        # Reject a matching robot-surface return before any uncertainty shell.
        # The occluded ray remains unknown; nearer external objects are retained.
        depth[own]=np.nan
        cam=self.c['camera'];valid=np.isfinite(depth)&(depth>=cam['depth_min_m'])&(depth<=cam['depth_max_m'])
        vv,uu=np.nonzero(valid);z=depth[vv,uu];k=np.asarray(cam['K'])
        points=np.column_stack(((uu+.5-k[0,2])*z/k[0,0],(vv+.5-k[1,2])*z/k[1,1],z))
        rgb_points=transform(points,self.rgb_from_depth)
        uv=rgb_points[:,:2]/np.maximum(rgb_points[:,2,None],1e-9)*np.diag(self.kr)[:2]+self.kr[:2,2]-.5
        h,w=frame.rgb.shape[:2]
        inside=(rgb_points[:,2]>0)&(uv[:,0]>=1)&(uv[:,0]<w-2)&(uv[:,1]>=1)&(uv[:,1]<h-2)
        return depth,points,vv,uu,rgb_points,uv,inside

    def aligned_depth_grid(self,frame):
        depth,points,v,u,_,uv,inside=self.project(frame)
        color=np.zeros((*depth.shape,3),np.uint8);mask=np.zeros(depth.shape,np.uint8)
        # Nominal zero-baseline proxy; this interpolation is RGB sampling only.
        # Native depth is neither hole-filled nor cropped to the RGB overlap.
        if inside.any():
            mx=np.full(depth.shape,-1,np.float32);my=mx.copy()
            mx[v[inside],u[inside]]=uv[inside,0];my[v[inside],u[inside]]=uv[inside,1]
            color=cv2.remap(frame.rgb,mx,my,cv2.INTER_LINEAR)
            mask[v[inside],u[inside]]=255
        self.color_mask=cv2.erode(mask,np.ones((3,3),np.uint8))
        return RGBDFrame(color,depth,frame.time_s,frame.rgb_time_s,frame.depth_time_s,frame.sequence)


def fit_stationary_yaw(old,current,minimum=20,limit=.06):
    old=np.asarray(old);current=np.asarray(current)
    if len(old)<minimum:return None
    angles=np.arctan2(current[:,0]*old[:,1]-current[:,1]*old[:,0],(current[:,:2]*old[:,:2]).sum(axis=1))
    center=float(np.median(angles));error=np.abs(np.arctan2(np.sin(angles-center),np.cos(angles-center)))
    selected=error<.035
    if selected.sum()<minimum:return None
    for _ in range(3):
        a=old[selected,:2];b=current[selected,:2]
        yaw=math.atan2(float((b[:,0]*a[:,1]-b[:,1]*a[:,0]).sum()),float((a*b).sum()))
        cs,sn=math.cos(yaw),math.sin(yaw)
        predicted=old.copy();predicted[:,:2]=old[:,:2]@np.array([[cs,-sn],[sn,cs]])
        residual=np.linalg.norm(predicted-current,axis=1)
        selected=residual<limit
        if selected.sum()<minimum:return None
    if selected.mean()<.4:return None
    return yaw,selected,float(np.median(residual[selected]))


def _depth_surface_grid(depth,camera,extrinsic):
    h,w=depth.shape;v,u=np.mgrid[:h,:w];k=np.asarray(camera['K']);off=camera['pixel_center_offset']
    cloud=np.stack(((u+off-k[0,2])*depth/k[0,0],(v+off-k[1,2])*depth/k[1,1],depth),axis=-1)
    cloud=cloud@extrinsic[:3,:3].T+extrinsic[:3,3]
    dx=cloud[1:-1,2:]-cloud[1:-1,:-2];dy=cloud[2:,1:-1]-cloud[:-2,1:-1]
    normals=np.cross(dx,dy);length=np.linalg.norm(normals,axis=2)
    normals=normals/np.maximum(length[...,None],1e-12)
    z=depth[1:-1,1:-1]
    smooth=np.ones(z.shape,bool)
    for other in [depth[:-2,1:-1],depth[2:,1:-1],depth[1:-1,:-2],depth[1:-1,2:]]:
        smooth&=np.isfinite(other)&(np.abs(other-z)<.04+.02*z)
    good=smooth&np.isfinite(z)&np.isfinite(normals).all(axis=2)&(length>1e-9)&(np.abs(normals[:,:,2])<.8)
    return cloud[1:-1,1:-1],normals,good


def depth_surface_samples(depth,camera,extrinsic,stride=6):
    cloud,normals,good=_depth_surface_grid(depth,camera,extrinsic)
    selected=np.zeros(good.shape,bool);selected[::stride,::stride]=True;good&=selected
    return cloud[good],normals[good]


def depth_surface_pyramid(depth,camera,extrinsic):
    return SurfaceSamplePyramid(*_depth_surface_grid(depth,camera,extrinsic))


def fit_stationary_depth_yaw(old_depth,current_depth,camera,extrinsic,seed=0.,*,yaw_limit=.15,diagnostics=None):
    """Search bounded measured yaw; an all-floor view has no yaw information."""
    previous=depth_surface_pyramid(old_depth,camera,extrinsic)
    current=depth_surface_pyramid(current_depth,camera,extrinsic)
    return register_stationary_depth_pair(previous,current,yaw_limit=yaw_limit,seed=seed,diagnostics=diagnostics)


class MaskedOdometry(RGBDOdometry):
    def __init__(self,c,adapter):
        super().__init__(c);self.adapter=adapter;self.stationary_rotation=False
        self._stationary_samples_cache=None;self._stationary_yaw_rate=0.
        self.stationary_yaw_diagnostic={}
        self.allow_stationary_depth_origin=False
    def _features(self,frame):
        valid=np.isfinite(frame.depth_m)&(frame.depth_m>=self.camera['depth_min_m'])&(frame.depth_m<=self.camera['depth_max_m'])
        z=np.where(valid,frame.depth_m,0).astype(np.float32)
        lo=cv2.erode(z,np.ones((3,3),np.uint8));hi=cv2.dilate(z,np.ones((3,3),np.uint8))
        mask=((valid&(lo>0)&(hi-lo<.04+.02*z)).astype(np.uint8)*255)&self.adapter.color_mask
        return self.orb.detectAndCompute(cv2.cvtColor(frame.rgb,cv2.COLOR_RGB2GRAY),mask)

    def step(self,frame):
        self.stationary_yaw_diagnostic={'status':'not_run','sequence':frame.sequence}
        if not self.stationary_rotation:return super().step(frame)
        if self.reference is None:
            result=super().step(frame)
            self._stationary_samples_cache=None
            if (not self.allow_stationary_depth_origin or result.tracked or self.initialized or result.reason not in
                    ('insufficient_rgbd_features','features_not_spatially_distributed')):
                return result
            # The startup origin is a local coordinate convention. Only this
            # already-constrained stationary stage may bootstrap from depth;
            # it still needs measured yaw information, never just a clear floor.
            samples=depth_surface_pyramid(frame.depth_m,self.camera,self.extrinsic)
            fit=register_stationary_depth_pair(samples,samples,yaw_limit=0.,
                diagnostics=self.stationary_yaw_diagnostic)
            if fit is None:return result
            kp,desc=self._features(frame)
            self.reference=(kp,desc,frame.depth_m.copy(),frame.time_s)
            self._stationary_samples_cache=(self.reference[2],samples)
            self.initialized=True
            return Tracking(self.pose.copy(),True,fit[1],'depth_yaw_origin_initialized',fit[2])
        frame.validate(self.config)
        if frame.time_s<=self.last_time or frame.sequence<=self.last_sequence:raise ValueError('RGB-D time and sequence must increase')
        self.last_time=frame.time_s;self.last_sequence=frame.sequence
        def reject(reason,count=0):return Tracking(self.pose.copy(),False,count,reason)
        kp,desc=self._features(frame)
        old_kp,old_desc,old_depth,old_time=self.reference;dt=frame.time_s-old_time
        if dt>self.p['max_reference_age_s']:return reject('rgbd_reference_lost_requires_reset')
        matches=[] if desc is None or old_desc is None else [a for pair in self.matcher.knnMatch(old_desc,desc,k=2) if len(pair)==2 for a,b in [pair] if a.distance<.72*b.distance]
        old_points=[];current_points=[];used=set()
        for m in sorted(matches,key=lambda x:x.distance):
            if m.trainIdx in used:continue
            used.add(m.trainIdx);u,v=old_kp[m.queryIdx].pt;x,y=kp[m.trainIdx].pt
            z=old_depth[int(round(v)),int(round(u))];now=frame.depth_m[int(round(y)),int(round(x))]
            if not (np.isfinite(z) and np.isfinite(now)):continue
            old_points.append([(u-self.k[0,2])*z/self.k[0,0],(v-self.k[1,2])*z/self.k[1,1],z])
            current_points.append([(x-self.k[0,2])*now/self.k[0,0],(y-self.k[1,2])*now/self.k[1,1],now])
        fit=None
        if len(old_points)>=self.p['min_inliers']:
            old_base=transform(np.asarray(old_points),self.extrinsic);current_base=transform(np.asarray(current_points),self.extrinsic)
            fit=fit_stationary_yaw(old_base,current_base,self.p['min_inliers'],self.config['development']['startup']['stationary_geometry_residual_limit_m'])
        cache=self._stationary_samples_cache
        previous=(cache[1] if cache is not None and cache[0] is old_depth else
            depth_surface_pyramid(old_depth,self.camera,self.extrinsic))
        current=depth_surface_pyramid(frame.depth_m,self.camera,self.extrinsic)
        yaw_limit=self.p['max_yaw_rate_rad_s']*dt+self.p['rotation_slack_rad']
        dense=register_stationary_depth_pair(previous,current,yaw_limit=yaw_limit,
            seed=self._stationary_yaw_rate*dt,diagnostics=self.stationary_yaw_diagnostic)
        if dense is not None:
            yaw,count,residual=dense;reason='measured_depth_stationary_yaw_icp'
        elif fit is not None:
            yaw,selected,residual=fit;count=int(selected.sum());reason='measured_rgbd_stationary_yaw_constraint'
        else:
            visual=self.stationary_rgb_yaw(frame,old_time,yaw_limit) if getattr(self,'allow_stationary_rgb_yaw',False) else None
            if visual is None:return reject('stationary_rgbd_geometry_rejected')
            yaw,count,detail=visual;residual=None;reason='measured_rgb_stationary_pivot_yaw'
            self.stationary_yaw_diagnostic=dict(status='accepted',source='native_rgb_pivot_bearings',
                yaw_rad=yaw,inliers=count,visual=detail,depth_attempt=self.stationary_yaw_diagnostic,
                inferred_metric_depth=False,translation_estimated=False)
        if abs(yaw)>self.p['max_yaw_rate_rad_s']*dt+self.p['rotation_slack_rad']:return reject('stationary_rgbd_rotation_jump')
        self.pose[2]=wrap(self.pose[2]+yaw)
        self.reference=(kp,desc,frame.depth_m.copy(),frame.time_s)
        self._stationary_samples_cache=(self.reference[2],current)
        self._stationary_yaw_rate=yaw/dt
        return Tracking(self.pose.copy(),True,count,reason,residual)


class NativeTargetTracker(TargetTracker):
    def __init__(self,c,category,adapter):super().__init__(c,category);self.adapter=adapter;self.complete_anchor=False
    def update_native(self,frame,pose,detections):
        if frame.sequence<=self.last_sequence:raise ValueError('Repeated target frame')
        self.last_sequence=frame.sequence
        _,cloud,_,_,_,uv,inside=self.adapter.project(frame)
        ids=np.flatnonzero(inside);pixels=np.rint(uv[inside]).astype(int)
        world=transform(transform(cloud,base_from_optical(self.config['camera'])),pose_matrix(pose))
        options=[]
        for detection in detections:
            mask=np.asarray(detection['mask'],bool)
            if mask.shape!=frame.rgb.shape[:2] or mask.sum()<self.config['perception']['min_mask_pixels'] or detection['score']<self.config['perception']['threshold']:continue
            selected=ids[mask[pixels[:,1],pixels[:,0]]]
            if len(selected)<20:continue
            center=np.median(world[selected],axis=0)
            cropped=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
            for surface in detection.get('surfaces',[]):
                sm=np.asarray(surface['mask'],bool)
                if sm.shape!=mask.shape or surface['score']<self.config['perception']['threshold']:continue
                take=ids[sm[pixels[:,1],pixels[:,0]]];plane=vertical_plane(world[take],self.config['docking'])
                if plane is None:continue
                anchor,normal,quality=plane
                if np.linalg.norm(anchor[:2]-center[:2])>self.config['docking']['max_target_surface_xy_m']:continue
                if normal@(pose[:2]-anchor[:2])<0:normal=-normal
                options.append(dict(center=center,surface=anchor,normal=normal,quality=quality,score=float(detection['score']),mask_center=float(np.nonzero(mask)[1].mean()/mask.shape[1]),cropped=cropped))
        if not options:return
        selected=max(options,key=lambda x:x['score']*x['quality'])
        if selected['cropped'] and not self.complete_anchor:return
        if self.fix is not None:
            associated=np.linalg.norm(selected['center'][:2]-self.fix['center'][:2])<=.3 and selected['normal']@self.fix['normal']>=math.cos(math.radians(25))
            if not associated:
                self.observations=[];self.complete_anchor=False
                if selected['cropped']:return
            elif selected['cropped']:
                selected['center']=self.fix['center'].copy()
                selected['surface']=self.fix['surface'].copy()
        self.observations.append((frame.sequence,frame.time_s));self.observations=self.observations[-10:]
        self.fix=dict(selected,time_s=frame.time_s,sequence=frame.sequence);self.mask_center=selected['mask_center']
        if not selected['cropped'] and self.confirmed(frame.time_s):self.complete_anchor=True

    def goal(self):
        if self.fix is None:return None
        distance=self.config['robot']['footprint_xy_m'][2]+self.config['development']['station_standoff_from_measured_surface_m'][self.category]
        xy=self.fix['surface'][:2]+self.fix['normal']*distance
        return np.array([*xy,math.atan2(-self.fix['normal'][1],-self.fix['normal'][0])])


class RotationReservationChecker:
    """Scoped prior for startup only; existing occupied voxels can veto it."""
    def __init__(self,strict,anchor,settings):
        self.strict=strict;self.grid=strict.grid;self.anchor=np.asarray(anchor).copy();self.settings=settings;self.last_reason='not_checked'
    def batch_poses(self,poses,kind=None,**kwargs):
        poses=np.asarray(poses).reshape(-1,3)
        if kind=='move':return np.zeros(len(poses),bool)
        a,b,c,d=self.grid.config['robot']['footprint_xy_m'];margin=self.grid.config['robot']['obstacle_margin_m']
        radius=math.hypot(max(abs(a),abs(c))+margin,max(abs(b),abs(d))+margin)
        drift=self.settings['maximum_center_drift_m']
        if radius+drift>self.settings['reservation_radius_m']:return np.zeros(len(poses),bool)
        hit=self.grid.occupied.any(axis=2);cells=np.column_stack(np.nonzero(hit))
        collision=False
        if len(cells):
            xy=self.grid.xy(cells)
            collision=bool((np.linalg.norm(xy-self.anchor[:2],axis=1)<=radius+drift+self.grid.resolution/math.sqrt(2)).any())
        valid=(np.linalg.norm(poses[:,:2]-self.anchor[:2],axis=1)<=drift+1e-9)&(not collision)
        self.last_reason='startup_clearance_prior_with_measured_obstacle_veto' if valid.all() else 'startup_prior_drift_or_observed_obstacle_violation'
        return valid


class Panorama:
    def __init__(self,settings):self.p=settings;self.anchor=None;self.last_pose=None;self.last_time=None;self.progress=0.;self.index=0;self.settled_since=None;self.started=None;self.views=0;self.failure=None
    def step(self,pose,time_s,stopped,coverage):
        pose=np.asarray(pose)
        if self.anchor is None:self.anchor=pose.copy();self.started=time_s
        if self.last_time is not None and time_s<=self.last_time:raise ValueError('Panorama time must increase')
        if self.last_pose is not None:
            delta=wrap(pose[2]-self.last_pose[2])
            if abs(delta)>.15+1.2*(time_s-self.last_time):self.failure='panorama_rotation_estimate_jump'
            self.progress+=delta
        self.last_pose=pose.copy();self.last_time=time_s
        if np.linalg.norm(pose[:2]-self.anchor[:2])>self.p['maximum_center_drift_m']:self.failure='panorama_center_drift'
        if time_s-self.started>=self.p['maximum_s']:self.failure='panorama_timeout'
        if self.failure:return np.zeros(2),False,self.failure
        target=min(2*math.pi,self.index*self.p['segment_rad'])
        if self.progress>=target-self.p['endpoint_tolerance_rad']:
            if not stopped:self.settled_since=None;return np.zeros(2),False,'panorama_settle'
            if self.settled_since is None:self.settled_since=time_s
            if time_s-self.settled_since<self.p['settled_observation_s']-1e-8:return np.zeros(2),False,'panorama_observe'
            self.views+=1;self.settled_since=None
            if target>=2*math.pi-1e-8:
                if coverage<self.p['minimum_observed_azimuth_fraction']:return np.zeros(2),False,'panorama_insufficient_measured_coverage'
                return np.zeros(2),True,'panorama_complete'
            self.index+=1
            return np.zeros(2),False,'panorama_next_segment'
        return np.array([0.,self.p['angular_speed_rad_s']]),False,'panorama_rotate'


def utility(features,penalties,profile,cost_weights,certified=True):
    if not certified:return -math.inf
    for k,w in profile.items():
        value=float(features.get(k,0));lo=-1 if k=='progress' else 0
        if not math.isfinite(value) or not lo<=value<=1:raise ValueError('Invalid normalized benefit')
    return sum(w*features.get(k,0) for k,w in profile.items())-sum(w*float(penalties.get(k,0)) for k,w in cost_weights.items())


class FemtoPolicy(DepthPolicy):
    def __init__(self,c,category,detector=None):
        super().__init__(c,category,detector=None)
        self.adapter=NativeAdapter(c);self.odometry=MaskedOdometry(c,self.adapter)
        self.native_detector=detector;self.native_frame=None
        self.target=NativeTargetTracker(c,category,self.adapter)
        self.panorama=Panorama(c['development']['startup']);self.leg=0
        self.prior_lease_checks=0;self.rotation_checker=None;self.station_memory={}
        # A faster startup actuator limit must not coarsen stage-2/3 primitives.
        travel_config=deepcopy(c)
        travel_config['execution']['angular_speed_rad_s']=c['development'].get('travel_angular_speed_rad_s',.4)
        self.planner.config=travel_config

    def set_goal(self,category):
        if not self.terminal or self.status!='arrived_rgbd_confirmed':raise ValueError('Goal switch requires confirmed stopped arrival')
        if self.target.fix is not None:self.station_memory[self.category]=deepcopy(self.target.fix)
        self.category=category;self.target=NativeTargetTracker(self.config,category,self.adapter)
        self.stage=1;self.terminal=False;self.status='next_goal_startup';self.started=None
        self.epoch=uuid.uuid4().hex;self.leg+=1;self.arrival_frames=[];self.last_arrival_target_sequence=-1
        self.panorama=Panorama(self.config['development']['startup']);self.rotation_checker=None
        self.coverage=ViewCoverage(self.config);self.prior_lease_checks=0
        self.previous_pose=None;self.previous_time=None;self.last_detection_s=-math.inf
        self.total_translation=self.reverse_distance=self.peek_rotation=0.;self.moves=self.reverse_moves=self.peeks=0
        # Odometry, map, timestamps and their coordinate frame are deliberately retained.

    def _lease_safe(self,pose,applied,command):
        if self.stage!=1:return leased_motion_safe(self.checker,pose,applied,command)
        if abs(command[0])>1e-12 or abs(applied[0])>.005:return False
        if self.rotation_checker is None:
            self.rotation_checker=RotationReservationChecker(self.checker,self.panorama.anchor,self.config['development']['startup'])
        self.prior_lease_checks+=1
        return leased_motion_safe(self.rotation_checker,pose,applied,command)

    def _startup(self,frame,pose,applied,stopped):
        command,done,status=self.panorama.step(pose,frame.time_s,stopped,self.coverage.fraction)
        self.status=status
        if self.panorama.failure:self.terminal=True
        if done:self.stage=2;self.status='stationary_panorama_handover';return np.zeros(2)
        return command

    def _align(self,frame,pose,stopped):
        # Keep measured geometry and stopped confirmation; a clipped RGB box
        # is not forced to the image centre as though it were the whole object.
        if self.target.fix is None or not self.target.fix.get('cropped',False):return super()._align(frame,pose,stopped)
        if not self.target.complete_anchor or not self.target.confirmed(frame.time_s):
            self.arrival_frames=[];self.status='cropped_target_reobservation_required';return np.zeros(2)
        goal=self.target.goal();p=self.config['planner'];d=self.config['docking']
        if np.linalg.norm(pose[:2]-goal[:2])<=p['goal_position_tolerance_m'] and abs(wrap(goal[2]-pose[2]))<=p['goal_yaw_tolerance_rad']:
            if stopped and self.target.fix['sequence']!=self.last_arrival_target_sequence:
                self.arrival_frames.append(frame.time_s);self.last_arrival_target_sequence=self.target.fix['sequence']
            if len(self.arrival_frames)>=d['stationary_confirmations'] and self.arrival_frames[-1]-self.arrival_frames[0]>=d['stationary_span_s']:
                self.status='arrived_rgbd_confirmed';self.terminal=True
            else:self.status='arrival_stop_and_verify'
            return np.zeros(2)
        self.arrival_frames=[]
        result=self.planner.route(self.checker,pose,goal)
        self.status='cropped_target_geometry_alignment' if result is not None else 'docking_route_blocked'
        return np.zeros(2) if result is None else result

    def step_native(self,frame,applied_vw=(0.,0.)):
        self.native_frame=frame.validate(self.config)
        self.odometry.stationary_rotation=self.stage==1 and self.config['development']['startup']['constrain_pose_to_stationary_rgbd_yaw']
        aligned=self.adapter.aligned_depth_grid(frame)
        # Detection runs on native RGB. Geometry association uses native depth.
        if self.native_detector is not None and frame.time_s-self.last_detection_s>=self.config['perception']['period_s']-1e-8:
            detections=self.native_detector.detect(frame,self.category)
            # The inherited step estimates pose first; defer target projection until then.
            self._pending_detections=detections
        else:self._pending_detections=None
        result=super().step(aligned,applied_vw)
        if self.stage==1 and frame.time_s-self.started>=self.config['development']['startup']['maximum_s']:
            self.terminal=True;self.status='panorama_timeout'
            result.update(command_vw=[0.,0.],terminal=True,status=self.status)
        if self._pending_detections is not None and result['tracking']['tracked']:
            self.target.update_native(frame,np.asarray(result['estimated_pose_se2']),self._pending_detections)
            self.last_detection_s=frame.time_s
        result.update(method_revision='rgbd-femto-dev-v1',semantic_detector_enabled=self.native_detector is not None,
            startup_clearance_prior_enabled=True,prior_scope='stationary_startup_rotation_only_not_free_map',
            measured_panorama_rotation_rad=self.panorama.progress,stationary_views=self.panorama.views,
            prior_lease_checks=self.prior_lease_checks,leg=self.leg,
            stationary_pose_constraint_during_startup=self.odometry.stationary_rotation,
            startup_xy_drift_directly_measured=not self.odometry.stationary_rotation)
        return result


class FemtoReceiver(CameraReceiver):
    def offer(self,packet,receiver_time_s):
        if packet.get('method_revision')!='rgbd-femto-dev-v1':return False
        if packet.get('stage')==1 and abs(packet['command_vw'][0])>1e-12:return False
        translated=dict(packet,method_revision='rgbd-v1')
        return super().offer(translated,receiver_time_s)
