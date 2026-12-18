"""Experimental three-stage RGB-D navigation with an explicitly cleared start.

The cleared-start volume is a separate, user-authorized protocol prior. It is
never inserted into the camera map. Static memory is qualified by observation
counts, source pose budget, age and valid tracking in this fixed classroom.
"""
from copy import deepcopy
from types import SimpleNamespace
import math
import numpy as np
from scipy.spatial import cKDTree
import cv2

from .navigation import FemtoPolicy,MaskedOdometry,load_development,NativeTargetTracker,depth_surface_samples
from rgbdnav.odometry import Tracking
from rgbdnav.visibility_map import VisibilityMap
from rgbdnav.contracts import base_from_optical,pose_matrix,transform,project_depth
from rgbdnav.planning import wrap,advance,sweep
from rgbnav.motion_lease import leased_motion_safe


def load_three_stage(path=None):
    from pathlib import Path
    c=load_development(path or Path(__file__).resolve().parents[1]/'config/femto_three_stage_v1.json')
    p=c['development']['three_stage']
    if not p['static_classroom_protocol'] or not p['cleared_start_translation_authorized']:
        raise ValueError('Three-stage experiment requires explicitly registered static scene and cleared-start departure')
    if p['write_start_prior_to_map']:raise ValueError('Start prior must never be written into the map')
    c['docking']['min_plane_inlier_ratio']=p['vertical_support_min_inlier_ratio']
    return c


def inside_boxes(points,boxes,padding=0.,whole_half=None):
    result=np.zeros(len(points),bool)
    for box in boxes:
        half=np.asarray(box['size'])/2+padding
        if whole_half is not None:half=half-np.asarray(whole_half)
        result|=(np.abs(points-np.asarray(box['center']))<=half+1e-9).all(axis=1)
    return result


def measured_box_proof(world,camera_from_map,depth,camera,settings,xy_size,z_size):
    """All eight corners and the exact enclosing integer pixel rectangle.

    Invalid pixels deny the proof. This removes the baseline's extra square /
    power-of-two pooling area; it does not interpolate or fill any depth.
    """
    if not len(world):return np.zeros(0,bool)
    k=np.asarray(camera['K']);low=np.full((len(world),2),np.inf);high=-low.copy()
    minimum_z=np.full(len(world),np.inf);maximum_z=-minimum_z.copy()
    for x in [-.5,.5]:
        for y in [-.5,.5]:
            for z in [-.5,.5]:
                point=transform(world+[x*xy_size,y*xy_size,z*z_size],camera_from_map)
                optical=point[:,2];uv=point[:,:2]/np.maximum(optical[:,None],1e-8)*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
                low=np.minimum(low,uv);high=np.maximum(high,uv);minimum_z=np.minimum(minimum_z,optical);maximum_z=np.maximum(maximum_z,optical)
    h,w=depth.shape
    good=(minimum_z>=camera['depth_min_m'])&(maximum_z<=settings['integration_max_depth_m'])&(low>=0).all(1)&(high<=[w-1,h-1]).all(1)
    ids=np.flatnonzero(good)
    if not len(ids):return good
    first=np.floor(low[ids]).astype(int);last=np.ceil(high[ids]).astype(int);span=last-first+1
    valid=np.isfinite(depth)&(depth>=camera['depth_min_m'])&(depth<=camera['depth_max_m']);safe=np.where(valid,depth,0).astype(np.float32)
    minimum=np.zeros(len(ids))
    for width,height in np.unique(span,axis=0):
        selected=(span==[width,height]).all(1)
        pooled=cv2.erode(safe,np.ones((height,width),np.uint8),anchor=(0,0),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        minimum[selected]=pooled[first[selected,1],first[selected,0]]
    error=settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*minimum**2
    good[ids]=minimum-error>maximum_z[ids]
    return good


class StaticVisibilityMap(VisibilityMap):
    def __init__(self,c):
        super().__init__(c);self.dev=c['development']['three_stage']
        self.seen=np.zeros_like(self.free_at,np.uint16)
        self.source_budget=np.zeros_like(self.free_at,np.float32)
        self.source_sequence=np.full_like(self.free_at,-1,np.int32)
        self.pose_budget=0.;self.last_pose=None;self.current_pose=np.zeros(3)
        self.archive=[];self.fine_free={};self.fine_rejected={};self.fine_queries=0

    def free_voxels(self):
        if not math.isfinite(self.time):return np.zeros_like(self.occupied)
        recent=self.time-self.free_at<=self.p['free_age_s']
        structure=((self.seen>=self.dev['static_min_observations'])&
            (self.time-self.free_at<=self.dev['static_memory_max_s'])&
            (self.pose_budget-self.source_budget<=self.dev['static_pose_budget_m']))
        return (recent|structure)&~self.occupied

    def layers(self):
        hit=self.occupied.any(axis=2)
        return self.free_voxels().all(axis=2)&~hit,hit

    def integrate(self,frame,pose):
        if self.last_pose is not None:
            self.pose_budget+=float(np.linalg.norm(pose[:2]-self.last_pose[:2]))*.01+abs(wrap(pose[2]-self.last_pose[2]))*.001
        self.last_pose=np.asarray(pose).copy();self.current_pose=np.asarray(pose).copy()
        if not self.archive or frame.time_s-self.archive[-1][0]>=.29:
            self.archive.append((frame.time_s,self.pose_budget,frame.sequence,
                np.linalg.inv(pose_matrix(pose)@base_from_optical(self.camera)),frame.depth_m.copy()))
        self.archive=[a for a in self.archive if frame.time_s-a[0]<=self.dev['static_memory_max_s']]
        stats=super().integrate(frame,pose)
        # Repair the baseline's XY bounding-box return filter: an external
        # obstacle in a gap between actual body boxes must remain an obstacle.
        optical=project_depth(frame.depth_m,self.camera,stride=self.p['obstacle_pixel_stride'])
        optical=optical[optical[:,2]<=self.p['integration_max_depth_m']]
        if len(optical):
            own=inside_boxes(transform(optical,base_from_optical(self.camera)),self.config['robot']['collision_boxes_base'])
            optical=optical[~own]
            error=self.p['depth_error_constant_m']+self.p['depth_error_quadratic_m']*optical[:,2]**2
            world_from_camera=pose_matrix(pose)@base_from_optical(self.camera)
            for fraction in np.linspace(-1,1,5):
                hits=transform(optical*(1+fraction*error/optical[:,2])[:,None],world_from_camera)
                cells=self.cells(hits[:,:2]);zi=np.floor((hits[:,2]-self.p['z_min_m'])/self.z_resolution).astype(int)
                valid=self.inside(cells)&(zi>=0)&(zi<len(self.z));self.occupied[cells[valid,0],cells[valid,1],zi[valid]]=True
        selected=self.free_at==np.float32(frame.time_s)
        self.seen[selected]=np.minimum(self.seen[selected].astype(np.int32)+1,65535)
        self.source_budget[selected]=self.pose_budget;self.source_sequence[selected]=frame.sequence
        stats.update(static_protocol=True,pose_budget_m=self.pose_budget,
            memory_qualified_free_voxels=int(self.free_voxels().sum()),start_prior_in_map=False,
            usable_full_height_free_columns=int(self.free_voxels().all(axis=2).sum()),
            free_layer='recent_or_repeated_static_with_pose_budget')
        return stats

    def fine_certified(self,keys,points):
        result=np.zeros(len(keys),bool);needed=[]
        for i,key in enumerate(map(tuple,keys)):
            cached=self.fine_free.get(key)
            if cached and self.time-cached[0]<=self.dev['static_memory_max_s'] and self.pose_budget-cached[1]<=self.dev['static_pose_budget_m']:result[i]=True
            elif self.fine_rejected.get(key)!=self.revision:needed.append(i)
        if not needed:return result
        ids=np.array(needed);counts=np.zeros(len(ids),np.int16);oldest=np.full(len(ids),np.inf);budget=np.full(len(ids),np.inf)
        proxy=SimpleNamespace(camera=self.camera,p=self.p,resolution=self.resolution/4,z_resolution=self.z_resolution/2)
        for timestamp,source_budget,sequence,camera_from_map,depth in reversed(self.archive):
            if self.pose_budget-source_budget>self.dev['static_pose_budget_m']:continue
            pending=np.flatnonzero(counts<2)
            if not len(pending):break
            good=measured_box_proof(points[ids[pending]],camera_from_map,depth,self.camera,self.p,proxy.resolution,proxy.z_resolution)
            selected=pending[good];counts[selected]+=1;oldest[selected]=timestamp;budget[selected]=source_budget
        for j,i in enumerate(ids):
            key=tuple(keys[i])
            if counts[j]>=2:self.fine_free[key]=(float(oldest[j]),float(budget[j]));result[i]=True
            else:self.fine_rejected[key]=self.revision
        self.fine_queries+=len(ids)
        return result


class BodySweep3D:
    """Full voxel bounds, actual registered collision boxes, and a fixed prior.

    Only voxels wholly contained in the CURRENT body are exempted. Padding,
    bounding-box gaps and newly swept space outside the start volume still need
    measured free evidence. Every measured obstacle vetoes the prior.
    """
    def __init__(self,grid):
        self.grid=grid;self.anchor=None;self.last_reason='not_checked';self.cache={};self.revision=-1
        self.boxes=grid.config['robot']['collision_boxes_base'];self.prior_queries=0

    def batch_poses(self,poses,**kwargs):
        g=self.grid
        if self.revision!=g.revision:
            self.cache={};self.revision=g.revision;self.free=g.free_voxels()
        results=[];r=g.resolution;hz=g.z_resolution/2;current=g.current_pose
        c,s=math.cos(current[2]),math.sin(current[2]);current_rot=np.array([[c,-s],[s,c]])
        margin=g.config['robot']['obstacle_margin_m']
        for pose in np.asarray(poses).reshape(-1,3):
            key=tuple(np.round(pose,6))
            if key in self.cache:results.append(self.cache[key]);continue
            c,s=math.cos(pose[2]),math.sin(pose[2]);rot=np.array([[c,-s],[s,c]])
            ids=[]
            for box in self.boxes:
                center=np.asarray(box['center']);half=np.asarray(box['size'])/2+margin
                corners=(center[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*half[:2])@rot.T+pose[:2]
                lo,hi=g.cells(corners.min(axis=0)),g.cells(corners.max(axis=0))
                if not g.inside(np.array([lo,hi])).all():ids=None;break
                x,y=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing='ij')
                cells=np.column_stack((x.ravel(),y.ravel()));local=(g.xy(cells)-pose[:2])@rot
                intersect=(np.abs(local-center[:2])<=half[:2]+r/2*(abs(c)+abs(s))).all(axis=1)
                cells=cells[intersect];zi=np.flatnonzero(np.abs(g.z-center[2])<=half[2]+hz)
                ids.append(np.column_stack((np.repeat(cells,len(zi),axis=0),np.tile(zi,len(cells)))))
            if ids is None:ok=False;self.last_reason='map_boundary'
            else:
                ijk=np.unique(np.concatenate(ids),axis=0);idx=tuple(ijk.T)
                xyz=np.column_stack((g.xy(ijk[:,:2]),g.z[ijk[:,2]]))
                own_local=xyz.copy();own_local[:,:2]=(xyz[:,:2]-current[:2])@current_rot
                own=inside_boxes(own_local,self.boxes,whole_half=[r/2*(abs(current_rot[0,0])+abs(current_rot[0,1]))]*2+[hz])
                prior=np.zeros(len(ijk),bool)
                if self.anchor is not None:
                    prior=np.linalg.norm(xyz[:,:2]-self.anchor[:2],axis=1)+r/math.sqrt(2)<=g.dev['cleared_start_radius_m']
                    # Cells straddling the circle boundary need not be wholly
                    # inside it when the ENTIRE queried padded body is inside.
                    # This uses exact body corners, not an enlarged start disk.
                    whole_body=True
                    for box in self.boxes:
                        h=np.asarray(box['size'])[:2]/2+margin
                        corners=(np.asarray(box['center'])[:2]+np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*h)@rot.T+pose[:2]
                        whole_body &= bool((np.linalg.norm(corners-self.anchor[:2],axis=1)<=g.dev['cleared_start_radius_m']).all())
                    if whole_body:prior[:]=True
                occupied=g.occupied[idx];missing=~(self.free[idx]|own|prior)
                if missing.any() and not occupied.any() and np.linalg.norm(pose[:2]-current[:2])<=.2 and abs(wrap(pose[2]-current[2]))<=.6:
                    # Refine only the local new sweep. These smaller boxes use
                    # actual archived depth, never interpolated free space.
                    coarse=ijk[missing]
                    if len(coarse)<=400:
                        offsets=np.array([[i,j,k] for i in range(4) for j in range(4) for k in range(2)])
                        keys=(coarse[:,None,:]*[4,4,2]+offsets).reshape(-1,3)
                        fxy=r/4;fz=g.z_resolution/2
                        fine=np.column_stack((g.origin+(keys[:,:2]+.5)*fxy,g.p['z_min_m']+(keys[:,2]+.5)*fz))
                        local=fine.copy();local[:,:2]=(fine[:,:2]-pose[:2])@rot
                        intersects=inside_boxes(local,self.boxes,padding=margin,whole_half=[-fxy/2*(abs(c)+abs(s))]*2+[-fz/2])
                        fine=fine[intersects];keys=keys[intersects]
                        ownlocal=fine.copy();ownlocal[:,:2]=(fine[:,:2]-current[:2])@current_rot
                        ownfine=inside_boxes(ownlocal,self.boxes,whole_half=[fxy/2*(abs(current_rot[0,0])+abs(current_rot[0,1]))]*2+[fz/2])
                        priorfine=np.zeros(len(fine),bool) if self.anchor is None else np.linalg.norm(fine[:,:2]-self.anchor[:2],axis=1)+fxy/math.sqrt(2)<=g.dev['cleared_start_radius_m']
                        pending=~(ownfine|priorfine)
                        if not pending.any() or g.fine_certified(keys[pending],fine[pending]).all():missing[:]=False
                ok=not(occupied.any() or missing.any())
                if occupied.any():self.last_reason='measured_obstacle_in_3d_body_sweep'
                elif missing.any():self.last_reason='unobserved_new_3d_body_volume'
                else:
                    self.last_reason='3d_body_sweep_certified';self.prior_queries+=int((prior&~self.free[idx]&~own).any())
            self.cache[key]=ok;results.append(ok)
        return np.asarray(results,bool)


def robust_planar_fit(old,new,seed=0):
    if len(old)<20:return None
    rng=np.random.default_rng(seed);best=None
    def fit(a,b):
        ac=a[:,:2].mean(axis=0);bc=b[:,:2].mean(axis=0)
        u,_,vt=np.linalg.svd((a[:,:2]-ac).T@(b[:,:2]-bc));rot=vt.T@u.T
        if np.linalg.det(rot)<0:vt[-1]*=-1;rot=vt.T@u.T
        return rot,bc-rot@ac
    for _ in range(120):
        ids=rng.choice(len(old),2,False)
        if np.linalg.norm(old[ids[0],:2]-old[ids[1],:2])<.15:continue
        rot,t=fit(old[ids],new[ids]);pred=old.copy();pred[:,:2]=old[:,:2]@rot.T+t
        good=np.linalg.norm(pred-new,axis=1)<.035
        if best is None or good.sum()>best.sum():best=good
    if best is None or best.sum()<20 or best.mean()<.4:return None
    for _ in range(3):
        rot,t=fit(old[best],new[best]);pred=old.copy();pred[:,:2]=old[:,:2]@rot.T+t
        residual=np.linalg.norm(pred-new,axis=1);best=residual<.035
        if best.sum()<20:return None
    if np.linalg.svd(old[best,:2]-old[best,:2].mean(0),compute_uv=False)[1]<.1:return None
    return rot,t,int(best.sum()),float(np.median(residual[best]))


def ray_plane_feature_depth(neighbours,rays):
    center=neighbours.mean(axis=1);_,singular,vt=np.linalg.svd(neighbours-center[:,None,:],full_matrices=False)
    normal=vt[:,-1,:];denominator=(normal*rays).sum(axis=1)
    residual=np.max(np.abs(((neighbours-center[:,None,:])*normal[:,None,:]).sum(axis=2)),axis=1)
    good=(singular[:,1]>singular[:,0]*.02)&(np.abs(denominator)>.05)&(residual<.005)
    z=(normal*center).sum(axis=1)/np.where(abs(denominator)>.001,denominator,1.)
    good&=np.isfinite(z)&(z>0)
    return rays*z[:,None],good


def fit_depth_se2_clouds(source,target,normals,initial=None):
    """Measured full-SE(2) point-to-plane registration, with rank rejection.

    No translation is fixed or inferred from the command. A floor or a single
    wall cannot supply all three directions and must reject this fallback.
    """
    if min(len(source),len(target))<80:return None
    tree=cKDTree(target);translation=np.zeros(2);yaw=0.
    if initial is not None:
        initial=np.asarray(initial,float)
        if initial.shape!=(3,) or not np.isfinite(initial).all():
            raise ValueError('Finite measured SE2 initial estimate required')
        translation=initial[:2].copy();yaw=float(initial[2])
    for _ in range(16):
        c,s=math.cos(yaw),math.sin(yaw);rot=np.array([[c,-s],[s,c]])
        rotated=source.copy();rotated[:,:2]=source[:,:2]@rot.T
        predicted=rotated.copy();predicted[:,:2]+=translation
        distance,index=tree.query(predicted,k=1,workers=1);n=normals[index]
        residual=((predicted-target[index])*n).sum(1)
        good=(distance<.18)&(abs(residual)<.06)
        if good.sum()<80 or good.mean()<.35:return None
        j=np.column_stack((n[:,0],n[:,1],-n[:,0]*rotated[:,1]+n[:,1]*rotated[:,0]))[good]
        weights=np.minimum(1.,.015/np.maximum(abs(residual[good]),1e-9));h=(j.T*weights)@j
        if np.linalg.eigvalsh(h/good.sum())[0]<.002:return None
        update=-np.linalg.solve(h,j.T@(weights*residual[good]))
        length=np.linalg.norm(update[:2]);translation+=update[:2]*min(1.,.04/max(length,1e-9));yaw+=float(np.clip(update[2],-.06,.06))
        if np.linalg.norm(update)<1e-5:break
    median=float(np.median(abs(residual[good])))
    if median>.015:return None
    c,s=math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s],[s,c]]),translation,int(good.sum()),median


class NativeMotionOdometry(MaskedOdometry):
    def __init__(self,c,adapter):
        super().__init__(c,adapter);self.native_reference=None;self.native_frame=None
        self.native_orb=cv2.ORB_create(nfeatures=5000,fastThreshold=8)
        self.reference_gray=None;self.reference_pixels=None;self.projection_sequence=None
        self._raw_features_cache=None;self.raw_reference_pixels=None;self.raw_reference_time=None
        self.allow_stationary_rgb_yaw=False
        self.allow_navigation_pivot=False
        self._execution_zero_since=None;self._execution_last_time=None
        self.navigation_pivot_diagnostic={'enabled':False}
        self.frontend_quality={'status':'legacy_feature_or_depth_fallback'}

    def navigation_pivot_allowed(self,time_s,applied_vw,previous_requested_vw):
        """Select a motion constraint only after a continuous settled interval.

        Feedback plus the previous output must both have zero linear velocity.
        This selects degrees of freedom; yaw still comes from sensor matching.
        The reference must itself lie after the conservative stopping interval.
        """
        p=self.config['execution'];now=float(time_s)
        settle=p['linear_speed_m_s']/p['linear_acceleration_m_s2']+1/p['observation_hz']
        applied=np.asarray(applied_vw,float)
        requested=None if previous_requested_vw is None else np.asarray(previous_requested_vw,float)
        valid=(self.allow_navigation_pivot and applied.shape==(2,) and np.isfinite(applied).all() and
            requested is not None and requested.shape==(2,) and np.isfinite(requested).all() and
            abs(applied[0])<1e-10 and abs(requested[0])<1e-10)
        gap=(self._execution_last_time is None or now<=self._execution_last_time or
            now-self._execution_last_time>p['max_observation_age_s']+1e-9)
        if not valid:self._execution_zero_since=None
        elif gap or self._execution_zero_since is None:self._execution_zero_since=now
        self._execution_last_time=now
        reference=self.reference
        reference_time=reference[3] if reference is not None else None
        enabled=bool(valid and reference_time is not None and self._execution_zero_since is not None and
            reference_time>=self._execution_zero_since+settle-1e-9 and
            0<now-reference_time<=self.p['max_reference_age_s']+1e-9)
        self.navigation_pivot_diagnostic=dict(enabled=enabled,zero_linear_since_s=self._execution_zero_since,
            conservative_settling_s=settle,reference_time_s=reference_time,
            source='receiver_feedback_and_previous_policy_output',yaw_from_measurements_only=True,
            translation_directly_measured=not enabled)
        return enabled

    def surface_samples(self,depth):
        optimization=self.config.get('development',{}).get('stage2_navigation',{}).get('depth_v2',{}).get('navigation_optimization',{})
        if optimization.get('sparse_depth_normals',False):
            from rgbd_v2.depth_samples import sparse_surface_samples
            return sparse_surface_samples(depth,self.camera,self.extrinsic)
        return depth_surface_samples(depth,self.camera,self.extrinsic)

    def points_for_pixels(self,pixels):
        f=self.native_frame;valid_out=np.zeros(len(pixels),bool)
        if not len(pixels):return np.empty((0,3)),valid_out
        if self.projection_sequence!=f.sequence:
            _,_,_,_,rgbpoints,uv,inside=self.adapter.project(f)
            self.projected_points=rgbpoints[inside];self.projected_tree=cKDTree(uv[inside]) if inside.sum()>=20 else None
            self.projection_sequence=f.sequence
        if self.projected_tree is None:return np.empty((0,3)),valid_out
        dist,ids=self.projected_tree.query(pixels,k=4);depths=self.projected_points[ids,2]
        valid=(dist[:,-1]<8)&(np.ptp(depths,axis=1)<.08+.04*np.median(depths,axis=1))
        if not valid.any():return np.empty((0,3)),valid_out
        k=self.adapter.kr.copy();k[:2,2]-=.5;p=pixels[valid]
        rays=np.column_stack(((p[:,0]-k[0,2])/k[0,0],(p[:,1]-k[1,2])/k[1,1],np.ones(len(p))))
        xyz,good=ray_plane_feature_depth(self.projected_points[ids[valid]],rays)
        valid_out[np.flatnonzero(valid)[good]]=True
        camera=deepcopy(self.camera);camera['pitch_down_deg']=self.config['development']['rgb']['pitch_down_deg']
        return transform(xyz[good],base_from_optical(camera)),valid_out

    def raw_native_features(self):
        f=self.native_frame
        if self._raw_features_cache is None or self._raw_features_cache[0] is not f:
            gray=cv2.cvtColor(f.rgb,cv2.COLOR_RGB2GRAY)
            kp,desc=self.native_orb.detectAndCompute(gray,None)
            pixels=np.array([item.pt for item in kp],dtype=np.float32).reshape(-1,2)
            self._raw_features_cache=(f,gray,pixels,desc)
        return self._raw_features_cache[1:]

    def native_features(self):
        _,pixels,desc=self.raw_native_features()
        if desc is None:self.feature_pixels=np.empty((0,2));return np.empty((0,3)),None
        points,valid=self.points_for_pixels(pixels);self.feature_pixels=pixels[valid]
        return points,desc[valid] if valid.any() else None

    def store_reference(self,points,desc,time_s,pixels):
        self.native_reference=(points,desc,time_s,self.pose.copy());self.reference_pixels=pixels.astype(np.float32).copy()
        self.reference_gray=cv2.cvtColor(self.native_frame.rgb,cv2.COLOR_RGB2GRAY)
        self.depth_reference=self.aligned_depth_current.copy()
        if self.allow_navigation_pivot and not self.stationary_rotation:
            # Keep both frontend models on the same accepted RGB-D frame.
            # No reference is synthesized from a rejected estimate or command.
            kp,masked_desc=self._features(self.aligned_frame_current)
            self.reference=(kp,masked_desc,self.depth_reference,time_s)
            self._stationary_samples_cache=None
        if self.allow_stationary_rgb_yaw:
            _,pixels,_=self.raw_native_features()
            self.raw_reference_pixels=pixels.copy();self.raw_reference_time=time_s

    def stationary_rgb_yaw(self,frame,old_time,yaw_limit):
        from .pivot_yaw import fit_rgb_pivot_yaw
        if (not self.stationary_rotation or not self.allow_stationary_rgb_yaw or
            self.raw_reference_time!=old_time or self.raw_reference_pixels is None or
            len(self.raw_reference_pixels)<self.p['min_inliers']):return None
        gray,_,_=self.raw_native_features();prior=self.raw_reference_pixels.reshape(-1,1,2)
        forward,status,error=cv2.calcOpticalFlowPyrLK(self.reference_gray,gray,prior,None,
            winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
        if forward is None:return None
        backward,backstatus,_=cv2.calcOpticalFlowPyrLK(gray,self.reference_gray,forward,None,winSize=(21,21),maxLevel=3)
        if backward is None:return None
        points=forward.reshape(-1,2);h,w=gray.shape
        good=(status.ravel().astype(bool)&backstatus.ravel().astype(bool)&
            (np.linalg.norm(backward-prior,axis=2).ravel()<.7)&(error.ravel()<20)&
            np.isfinite(points).all(1)&(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h))
        # Duplicate converged tracks do not multiply geometric support.
        ids=np.flatnonzero(good)
        if len(ids):ids=ids[np.unique(np.rint(points[ids]).astype(int),axis=0,return_index=True)[1]]
        k=self.adapter.kr.copy();k[:2,2]-=.5
        camera=dict(self.camera,pitch_down_deg=self.config['development']['rgb']['pitch_down_deg'])
        return fit_rgb_pivot_yaw(prior.reshape(-1,2)[ids],points[ids],k,base_from_optical(camera),
            yaw_limit=yaw_limit,geometry=self.p,image_shape=gray.shape)

    def depth_motion_fit(self, depth):
        source,_=self.surface_samples(self.depth_reference)
        current,normals=self.surface_samples(depth)
        return fit_depth_se2_clouds(source,current,normals)

    def step(self,frame):
        self.aligned_depth_current=frame.depth_m
        self.aligned_frame_current=frame
        if self.stationary_rotation:
            result=super().step(frame)
            if result.tracked:
                points,desc=self.native_features();self.store_reference(points,desc,frame.time_s,self.feature_pixels)
            return result
        if frame.time_s<=self.last_time or frame.sequence<=self.last_sequence:raise ValueError('Noncausal odometry input')
        self.last_time=frame.time_s;self.last_sequence=frame.sequence
        points,desc=self.native_features()
        if self.native_reference is None:return Tracking(self.pose.copy(),False,0,'native_reference_uninitialized')
        old,old_desc,t,anchor=self.native_reference;dt=frame.time_s-t
        if dt>.5:return Tracking(self.pose.copy(),False,0,'rgbd_reference_lost_requires_reset')
        matches=[] if desc is None or old_desc is None else [a for pair in self.matcher.knnMatch(old_desc,desc,k=2) if len(pair)==2 for a,b in [pair] if a.distance<.72*b.distance]
        used=set();unique=[]
        for m in sorted(matches,key=lambda m:m.distance):
            if m.trainIdx not in used:used.add(m.trainIdx);unique.append(m)
        feature_old=old[[m.queryIdx for m in unique]];feature_current=points[[m.trainIdx for m in unique]]
        fit=robust_planar_fit(feature_old,feature_current,frame.sequence) if len(unique)>=20 else None
        reference_pixels=self.feature_pixels.copy();reason='native_rgbd_measured_se2'
        if (fit is None or fit[2]<40) and self.reference_gray is not None and self.reference_pixels is not None and len(self.reference_pixels)>=20:
            current_gray=cv2.cvtColor(self.native_frame.rgb,cv2.COLOR_RGB2GRAY);prior=self.reference_pixels.reshape(-1,1,2)
            forward,st,error=cv2.calcOpticalFlowPyrLK(self.reference_gray,current_gray,prior,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
            if forward is not None:
                backward,bs,_=cv2.calcOpticalFlowPyrLK(current_gray,self.reference_gray,forward,None,winSize=(21,21),maxLevel=3)
                if backward is not None:
                    good=st.ravel().astype(bool)&bs.ravel().astype(bool)&(np.linalg.norm(backward-prior,axis=2).ravel()<.7)&(error.ravel()<20)
                    pixels=forward.reshape(-1,2)[good];flow_points,depth_good=self.points_for_pixels(pixels)
                    source=old[good][depth_good]
                    flow_fit=robust_planar_fit(source,flow_points,frame.sequence) if len(source)>=20 else None
                    if flow_fit is not None and (fit is None or flow_fit[2]>fit[2]):
                        fit=flow_fit;points=flow_points;desc=None;reference_pixels=pixels[depth_good];reason='native_rgbd_flow_measured_se2'
                        feature_old,feature_current=source,flow_points
        if fit is None:
            fit=self.depth_motion_fit(frame.depth_m)
            reason='native_depth_full_se2_rank_checked'
        if fit is None:return Tracking(self.pose.copy(),False,len(unique),'native_rgbd_and_depth_se2_rejected')
        joint=self.config.get('development',{}).get('stage2_navigation',{}).get('slam',{}).get('joint_depth',{})
        if joint.get('enabled',False) and reason!='native_depth_full_se2_rank_checked' and joint.get('method')=='joint_residual':
            from .stage2_registration import fit_joint_rgbd
            source,source_normals=self.surface_samples(self.depth_reference)
            current,current_normals=self.surface_samples(frame.depth_m)
            fitted=fit_joint_rgbd(feature_old,feature_current,source,current,current_normals,fit,joint.get('depth_weight',.25))
            self.frontend_quality=dict(status='joint_registration_rejected_keep_measured_features',rank_rejection_unchanged=True)
            if fitted is not None:
                reverse_seed=(fitted[0].T,-fitted[0].T@fitted[1],fitted[2],fitted[3])
                reverse=fit_joint_rgbd(feature_current,feature_old,current,source,source_normals,reverse_seed,joint.get('depth_weight',.25))
                if reverse is not None:
                    cycle=np.linalg.norm(reverse[0]@fitted[1]+reverse[1]);rotcycle=reverse[0]@fitted[0]
                    angle=abs(math.atan2(rotcycle[1,0],rotcycle[0,0]))
                    if cycle<=.005 and angle<=.005:
                        fit=fitted;reason='native_joint_sparse_dense_se2'
                        self.frontend_quality=dict(status='joint_sparse_dense_bidirectional_consistent',
                            cycle_translation_m=float(cycle),cycle_yaw_rad=angle,rank_rejection_unchanged=True)
        elif joint.get('enabled',False) and reason!='native_depth_full_se2_rank_checked':
            source,source_normals=self.surface_samples(self.depth_reference)
            current,current_normals=self.surface_samples(frame.depth_m)
            dense=fit_depth_se2_clouds(source,current,current_normals)
            self.frontend_quality=dict(status='dense_unavailable_keep_measured_features',
                sparse_residual_m=fit[3],rank_rejection_unchanged=True)
            if dense is not None:
                backward=fit_depth_se2_clouds(current,source,source_normals)
                sparse_angle=math.atan2(fit[0][1,0],fit[0][0,0]);dense_angle=math.atan2(dense[0][1,0],dense[0][0,0])
                agreement=np.linalg.norm(fit[1]-dense[1])<=joint.get('maximum_sparse_dense_translation_m',.015) and abs(wrap(sparse_angle-dense_angle))<=.02
                cycle_translation=math.inf;cycle_yaw=math.inf
                if backward is not None:
                    cycle_translation=float(np.linalg.norm(backward[0]@dense[1]+backward[1]))
                    rotation=backward[0]@dense[0];cycle_yaw=abs(math.atan2(rotation[1,0],rotation[0,0]))
                consistent=(agreement and backward is not None and
                    max(dense[3],backward[3])<=joint.get('maximum_dense_residual_m',.006) and
                    cycle_translation<=joint.get('maximum_cycle_translation_m',.006) and cycle_yaw<=.008)
                self.frontend_quality.update(status='sparse_and_bidirectional_depth_consistent' if consistent else 'dense_disagreement_keep_measured_features',
                    dense_residual_m=dense[3],bidirectional_cycle_translation_m=cycle_translation if math.isfinite(cycle_translation) else None,
                    bidirectional_cycle_yaw_rad=cycle_yaw if math.isfinite(cycle_yaw) else None)
                if consistent:fit=dense;reason='native_rgbd_bidirectional_depth_consistent_se2'
        # V3 may corroborate a proposal before either pose or reference is
        # committed. Historical/non-V3 policies retain their original path.
        validate_candidate=getattr(self,'validate_native_motion',None)
        if validate_candidate is not None:
            fit,reason=validate_candidate(frame,fit,reason,dt)
            if fit is None:return Tracking(self.pose.copy(),False,0,reason)
        rot,t,count,residual=fit;delta=-rot.T@t;dyaw=-math.atan2(rot[1,0],rot[0,0])
        if np.linalg.norm(delta)>.5*dt+.012 or abs(dyaw)>1.2*dt+.025:return Tracking(self.pose.copy(),False,count,'native_rgbd_motion_jump',residual)
        c,s=math.cos(anchor[2]),math.sin(anchor[2]);xy=anchor[:2]+np.array([[c,-s],[s,c]])@delta
        self.pose=np.array([*xy,wrap(anchor[2]+dyaw)])
        self.store_reference(points,desc,frame.time_s,reference_pixels)
        return Tracking(self.pose.copy(),True,count,reason,residual)


class ThreeStagePolicy(FemtoPolicy):
    def __init__(self,c,category,detector=None):
        super().__init__(c,category,detector)
        self.grid=StaticVisibilityMap(c);self.checker=BodySweep3D(self.grid)
        self.odometry=NativeMotionOdometry(c,self.adapter)
        self.start_prior_anchor=None;self.semantic_pause_started=None;self.view_pause_until=None
        self.target=AssociatedTargetTracker(c,category,self.adapter)
        self.semantic_pause_used=0.;self.last_exploration_anchor=np.zeros(3)
        self.reobserve=None;self.reobserve_count=0

    def set_goal(self,category):
        super().set_goal(category)
        self.target=AssociatedTargetTracker(self.config,category,self.adapter)
        self.start_prior_anchor=None;self.checker.anchor=None;self.semantic_pause_used=0.
        # Keep the map frame and pose, but acquire a fresh stationary reference;
        # the aligned-grid reference predates the native-RGB travel segment.
        self.odometry.reference=None;self.odometry.native_reference=None
        self.reobserve=None;self.reobserve_count=0

    def _startup(self,frame,pose,applied,stopped):
        if self.start_prior_anchor is None:self.start_prior_anchor=pose.copy();self.checker.anchor=pose.copy()
        # Briefly hold a freshly observed station for independent detections.
        if self.target.fix is not None and not self.target.complete_anchor and frame.time_s-self.target.fix['time_s']<=.6 and self.semantic_pause_used<2.:
            self.semantic_pause_used+=.1;self.status='startup_station_reobservation';return np.zeros(2)
        return super()._startup(frame,pose,applied,stopped)

    def step_native(self,frame,applied_vw=(0.,0.)):
        self.current_applied=np.asarray(applied_vw,float)
        self.odometry.native_frame=frame
        result=super().step_native(frame,applied_vw)
        result.update(three_stage_experiment=True,cleared_start_departure_prior=True,
            prior_scope='fixed_start_radius_0p50m_turn_and_departure_not_free_map',
            start_prior_written_to_map=False,body_sweep_reason=self.checker.last_reason,
            cleared_start_prior_queries=self.checker.prior_queries,
            fine_measured_box_queries=self.grid.fine_queries,
            fine_certified_boxes=len(self.grid.fine_free),
            target_identity_anchor=self.target.complete_anchor,
            rejected_partial_identity_updates=getattr(self.target,'rejected_partials',0))
        return result

    def _travel(self,frame,pose,stopped):
        if self.reobserve is not None:
            state=self.reobserve
            if state['mode']=='turn':
                error=wrap(state['yaw']-pose[2])
                if abs(error)>.03 and frame.time_s-state['started']<3.:
                    self.status='certified_corridor_reobservation_turn';return np.array([0.,np.clip(error*1.5,-.25,.25)])
                state['mode']='observe';state['until']=frame.time_s+.8
            if frame.time_s<state['until']:
                self.status='corridor_stopped_reobservation';return np.zeros(2)
            self.reobserve=None
        # Current-frame geometry is still mandatory at final arrival. Earlier
        # confirmed station geometry can guide approach in the same map frame.
        remembered=self.target.complete_anchor and self.target.fix is not None and frame.time_s-self.target.fix['time_s']<60
        if remembered:
            goal=self.target.goal()
            if np.linalg.norm(pose[:2]-goal[:2])<=self.config['planner']['goal_position_tolerance_m']:
                self.status='target_approach_brake_before_handover'
                if stopped:self.stage=3;self.status='target_alignment_handover'
                return np.zeros(2)
            command=self.local_command(pose,goal)
            self.status='remembered_station_approach' if command is not None else 'station_route_not_certified'
            if command is None:
                command=self.start_reobservation(frame,pose)
            return np.zeros(2) if command is None else command
        # Rank observed corridor evidence before the first departure. A goal
        # direction is not free-space evidence; every executed prefix is gated.
        candidates=self.corridor_goals(pose)
        for _,goal in sorted(candidates,key=lambda x:-x[0])[:5]:
            command=self.local_command(pose,goal)
            if command is not None:self.status='body_aware_observed_exploration';return command
        command=self.start_reobservation(frame,pose)
        if command is not None:return command
        self.status='no_certified_3d_exploration_route';return np.zeros(2)

    def corridor_goals(self,pose):
        g=self.grid;free=g.free_voxels();zi=np.flatnonzero((g.z>=.3)&(g.z<=1.075));candidates=[]
        for angle in [0.,.35,-.35,.7,-.7,1.05,-1.05,1.4,-1.4]:
            yaw=pose[2]+angle;direction=np.array([math.cos(yaw),math.sin(yaw)]);side=np.array([-direction[1],direction[0]])
            points=np.array([pose[:2]+distance*direction+offset*side for distance in [.4,.6,.8,1.,1.2] for offset in [-.2,0,.2]])
            cells=g.cells(points)
            if not g.inside(cells).all():continue
            evidence=free[cells[:,0],cells[:,1]][:,zi].mean(axis=0)
            obstruction=g.occupied[cells[:,0],cells[:,1]].any(axis=1).mean()
            score=.6*evidence.mean()+.4*np.quantile(evidence,.2)+.1*math.cos(angle)-.03*abs(angle)-.7*obstruction
            candidates.append((float(score),np.array([*(pose[:2]+direction),wrap(yaw)])))
        return candidates

    def start_reobservation(self,frame,pose):
        if self.reobserve_count>=2:return None
        for delta in ([.35,-.35] if self.reobserve_count%2==0 else [-.35,.35]):
            command=np.array([0.,math.copysign(.25,delta)])
            if not sweep(self.checker,pose,command,abs(delta)/.25):continue
            if not leased_motion_safe(self.checker,pose,getattr(self,'current_applied',np.zeros(2)),command):continue
            self.reobserve_count+=1;self.reobserve={'mode':'turn','yaw':wrap(pose[2]+delta),'started':frame.time_s}
            self.status='certified_corridor_reobservation_turn';return command
        return None

    def local_command(self,pose,goal,precision=False):
        distance=float(np.linalg.norm(goal[:2]-pose[:2]));bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0])
        position_done=precision and distance<=self.config['planner']['goal_position_tolerance_m']
        desired=wrap(bearing-pose[2]) if distance>.06 and not position_done else wrap(goal[2]-pose[2])
        rate=0. if abs(desired)<.02 else float(np.clip(1.5*desired,-.4,.4))
        speed=0. if position_done or abs(desired)>.5 or distance<.04 else min(.05 if precision else .15,distance*.8)
        actions=[(speed,rate),(speed,0.),(speed*.65,rate),(speed/3,rate),(min(speed,.03),rate),(0.,rate)]
        ranked=[]
        for command in actions:
            if np.max(np.abs(command))<1e-6:continue
            if not sweep(self.checker,pose,command,.4):continue
            if not leased_motion_safe(self.checker,pose,getattr(self,'current_applied',np.zeros(2)),command):continue
            q=advance(pose,command,.4)
            cost=np.linalg.norm(goal[:2]-q[:2])+(.12 if distance>.08 else .4)*abs(wrap((bearing if distance>.08 else goal[2])-q[2]))
            ranked.append((cost,np.asarray(command)))
        return min(ranked,key=lambda x:x[0])[1] if ranked else None

    def _align(self,frame,pose,stopped):
        if self.target.complete_anchor and self.target.fix is not None and frame.time_s-self.target.fix['time_s']<60 and np.linalg.norm(self.target.goal()[:2]-pose[:2])>self.config['planner']['goal_position_tolerance_m']:
            self.stage=2;self.arrival_frames=[];self.status='updated_geometry_return_to_approach';return np.zeros(2)
        if not self.target.confirmed(frame.time_s):
            self.arrival_frames=[];self.status='target_reobservation_required'
            if self.target.complete_anchor and self.target.fix is not None:
                yaw=wrap(self.target.goal()[2]-pose[2]);command=np.array([0.,np.clip(yaw*1.5,-.3,.3)])
                if abs(yaw)>.08 and sweep(self.checker,pose,command,.4):
                    self.status='station_reobservation_turn';return command
            return np.zeros(2)
        goal=self.target.goal();position=np.linalg.norm(goal[:2]-pose[:2]);yaw=abs(wrap(goal[2]-pose[2]))
        if position<=.08 and yaw<=.12:
            if stopped and self.target.fix['sequence']!=self.last_arrival_target_sequence:
                self.arrival_frames.append(frame.time_s);self.last_arrival_target_sequence=self.target.fix['sequence']
            self.status='arrival_stop_and_verify'
            if len(self.arrival_frames)>=2 and self.arrival_frames[-1]-self.arrival_frames[0]>=.3:
                self.status='arrived_rgbd_confirmed';self.terminal=True
            return np.zeros(2)
        self.arrival_frames=[];command=self.local_command(pose,goal,True)
        self.status='measured_geometry_precision_alignment' if command is not None else 'precision_3d_sweep_blocked'
        return np.zeros(2) if command is None else command


class AssociatedTargetTracker(NativeTargetTracker):
    def update_native(self,frame,pose,detections):
        previous=(self.complete_anchor,deepcopy(self.fix),list(self.observations),self.mask_center)
        super().update_native(frame,pose,detections)
        if previous[0] and not self.complete_anchor and self.fix is not None and self.fix['sequence']!=frame.sequence:
            # An incompatible PARTIAL candidate was rejected. Keep the already
            # classified identity, without renewing its timestamp/confirmation.
            self.complete_anchor,self.fix,self.observations,self.mask_center=previous
            self.rejected_partials=getattr(self,'rejected_partials',0)+1
        if self.fix is not None and self.fix['sequence']==frame.sequence:
            n=self.fix['normal'];center=self.fix['center'];surface=self.fix['surface']
            surface[:2]=center[:2]-n*(n@(center[:2]-surface[:2]))
