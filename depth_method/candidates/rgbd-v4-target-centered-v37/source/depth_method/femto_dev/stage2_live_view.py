"""Short view prediction from the current RGB-D frame, never a pose/free proof."""
import math
import numpy as np
from .navigation import depth_surface_samples
from .stage2_slam import inverse
from .stage2_observability import se2_information
from rgbdnav.contracts import transform,pose_matrix,base_from_optical
from rgbdnav.planning import advance


class CurrentFrameView:
    def __init__(self,grid,adapter,settings,pose,cloud,normals,features,sequence,time_s):
        self.grid,self.adapter,self.settings=grid,adapter,settings
        self.pose=np.asarray(pose,float).copy()
        self.cloud,self.normals,self.features=[np.asarray(x,float).reshape(-1,3).copy()
            for x in (cloud,normals,features)]
        self.sequence,self.time_s=int(sequence),float(time_s)
        self.available=bool(len(self.cloud) or len(self.features))
        self.optical_from_base=np.linalg.inv(base_from_optical(grid.camera))
        self.cache={};self.last_assessment=None

    @classmethod
    def capture(cls,grid,slam,adapter,settings):
        frame=getattr(slam,'native_frame',None)
        depth=getattr(slam,'aligned_depth_current',None)
        if frame is None or depth is None or abs(frame.time_s-grid.time)>1e-7:return None
        cloud,normals=depth_surface_samples(depth,grid.camera,slam.extrinsic)
        features,_=slam.native_features()
        return cls(grid,adapter,settings,grid.current_pose,cloud,normals,features,frame.sequence,frame.time_s)

    def _visible(self,points,pose,features=False):
        moved=transform(transform(points,pose_matrix(self.pose)),np.linalg.inv(pose_matrix(pose)))
        optical=transform(moved,self.optical_from_base);z=optical[:,2]
        camera=self.grid.camera;k=np.asarray(camera['K'])
        uv=optical[:,:2]/np.maximum(z[:,None],1e-9)*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
        # Match the odometry's native depth range, rather than only the map's
        # shorter integration range. Distant walls also affect conditioning.
        valid=((z>=camera['depth_min_m'])&(z<=camera['depth_max_m'])&
            (uv>=1).all(1)&(uv<[camera['width']-2,camera['height']-2]).all(1))
        valid&=np.linalg.norm(uv+camera['pixel_center_offset']-[camera['width']/2,camera['height']/2],axis=1)<camera['width']/2-2
        ids=np.flatnonzero(valid);pixels=np.rint(uv[ids]).astype(int)
        own=self.adapter.self_depth[pixels[:,1],pixels[:,0]]
        valid[ids]&=~np.isfinite(own)|(z[ids]<own-.02)
        if features:
            rgb=transform(optical,self.adapter.rgb_from_depth);kr=self.adapter.kr
            pixels=rgb[:,:2]/np.maximum(rgb[:,2,None],1e-9)*np.diag(kr)[:2]+kr[:2,2]-.5
            mode=self.grid.config['development']['rgb']
            valid&=((rgb[:,2]>0)&(pixels>=1).all(1)&(pixels<[mode['width']-2,mode['height']-2]).all(1))
        return moved,valid

    def assess(self,pose):
        key=np.asarray(pose,float).tobytes()
        if key in self.cache:return self.cache[key]
        points,valid=self._visible(self.cloud,pose)
        normals=self.normals@pose_matrix(self.pose)[:3,:3].T@pose_matrix(pose)[:3,:3]
        eigenvalues=se2_information(points[valid],normals[valid])
        _,visible=self._visible(self.features,pose,features=True)
        count=int(visible.sum());p=self.settings
        feature_support=min(1.,count/p['strong_feature_count']) if count>=p['minimum_feature_count'] else 0.
        depth_support=(min(1.,max(0.,float(eigenvalues[0]))/p['strong_depth_eigenvalue'])
            if valid.sum()>=p['minimum_depth_samples'] else 0.)
        result=dict(support=max(feature_support,depth_support),current_RGBD_features=count,
            current_depth_samples=int(valid.sum()),predicted_SE2_eigenvalues=eigenvalues.tolist())
        self.cache[key]=result;return result

    def path_support(self,pose,commands):
        p=self.settings['current_frame_horizon'];remaining=p['duration_s'];cursor=np.asarray(pose,float).copy()
        minimum=self.assess(cursor)['support'];samples=[]
        for command,duration in commands:
            duration=min(float(duration),remaining)
            if duration<=0:break
            count=max(1,int(math.ceil(duration/p['sample_interval_s'])))
            for t in np.linspace(0,duration,count+1)[1:]:
                report=self.assess(advance(cursor,command,t));minimum=min(minimum,report['support'])
                samples.append(dict(time_into_edge_s=float(t),**report))
            cursor=advance(cursor,command,duration);remaining-=duration
            if remaining<=1e-9:break
        self.last_assessment=dict(available=self.available,source_sequence=self.sequence,source_time_s=self.time_s,
            horizon_s=p['duration_s']-remaining,minimum_support=minimum,samples=samples,
            current_frame_only=True,future_input=False,prediction_only=True,
            localization_acceptance_unchanged=True,free_space_authority=False)
        return minimum
