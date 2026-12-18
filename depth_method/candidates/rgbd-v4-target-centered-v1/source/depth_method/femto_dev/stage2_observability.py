"""Measured-map view predictions for planning, never localization or free proofs."""
import math
import numpy as np
from rgbdnav.contracts import pose_matrix,base_from_optical,transform
from rgbdnav.planning import advance


def se2_information(points, normals):
    """Point-to-plane information: a single wall leaves translation ambiguous."""
    if not len(points):
        return np.zeros(3)
    j = np.column_stack((normals[:,0],normals[:,1],
                         -normals[:,0]*points[:,1]+normals[:,1]*points[:,0]))
    return np.linalg.eigvalsh(j.T@j/len(j))


class LocalizationViewModel:
    def __init__(self, grid, slam, adapter, settings):
        self.grid,self.adapter,self.settings = grid,adapter,settings
        self.cloud,self.normals,self.features = [np.empty((0,3)) for _ in range(3)]
        self.cache = {}
        self.current_frame_view = None
        clouds,normals,features = [],[],[]
        archive = getattr(grid,'archive',[])
        keyframes = getattr(slam,'keyframes',[])
        ids = [i for i,k in enumerate(keyframes) if 0<=grid.time-k.time_s<=grid.dev['static_memory_max_s']]
        if len(ids)>settings['maximum_keyframes']:
            ids = [ids[j] for j in np.linspace(0,len(ids)-1,settings['maximum_keyframes'],dtype=int)]
        self.sources = 0
        self.last_source_sequence = None
        for i in ids:
            keyframe = keyframes[i]
            # Use an earlier retained source's budget, conservatively, rather
            # than inventing a calibrated covariance for these keyframes.
            earlier = [a for a in archive if 0<=keyframe.time_s-a[0]<=.35]
            if not earlier or grid.pose_budget-earlier[-1][1]>grid.dev['static_pose_budget_m']:
                continue
            source = slam.source_pose(i,keyframe.odom_pose)
            m = pose_matrix(source)
            clouds.append(transform(keyframe.cloud,m))
            normals.append(keyframe.normals@m[:3,:3].T)
            features.append(transform(keyframe.points,m))
            self.sources += 1
            self.last_source_sequence = keyframe.sequence
        if clouds:
            points = np.concatenate(clouds)
            _,indices = np.unique(np.floor(points/settings['cloud_voxel_m']).astype(int),axis=0,return_index=True)
            self.cloud,self.normals = points[indices],np.concatenate(normals)[indices]
            points = np.concatenate(features)
            _,indices = np.unique(np.floor(points/settings['feature_voxel_m']).astype(int),axis=0,return_index=True)
            self.features = points[indices]
        self.available = bool(len(self.cloud) or len(self.features))

    def _project(self, points, pose):
        camera = self.grid.camera
        optical = transform(points,np.linalg.inv(pose_matrix(pose)@base_from_optical(camera)))
        z = optical[:,2]
        k = np.asarray(camera['K'])
        uv = optical[:,:2]/np.maximum(z[:,None],1e-9)*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
        width,height = camera['width'],camera['height']
        valid = ((z>=camera['depth_min_m']) & (z<=self.grid.p['integration_max_depth_m']) &
                 (uv>=1).all(1) & (uv<[width-2,height-2]).all(1))
        valid &= np.linalg.norm(uv+.5-[width/2,height/2],axis=1)<width/2-2
        ids = np.flatnonzero(valid)
        pixels = np.rint(uv[ids]).astype(int)
        own_depth = self.adapter.self_depth[pixels[:,1],pixels[:,0]]
        valid[ids] &= ~np.isfinite(own_depth) | (z[ids]<own_depth-.02)
        return optical,uv,valid

    def assess(self, pose):
        key = tuple(map(float,pose))
        if key in self.cache:
            return self.cache[key]
        if not self.available:
            return dict(available=False,support=0.,reason='no_qualified_measured_view_model')
        optical,uv,valid = self._project(self.cloud,pose)
        ids = np.flatnonzero(valid)
        if len(ids):
            bins = np.floor(uv[ids]/self.settings['projection_bin_pixels']).astype(int)
            width = math.ceil(self.grid.camera['width']/self.settings['projection_bin_pixels'])
            order = np.argsort(optical[ids,2])
            _,first = np.unique((bins[:,0]+bins[:,1]*width)[order],return_index=True)
            ids = ids[order[first]]
        base = transform(self.cloud[ids],np.linalg.inv(pose_matrix(pose)))
        normals = self.normals[ids]@pose_matrix(pose)[:3,:3]
        eigenvalues = se2_information(base,normals)
        optical,_,visible = self._project(self.features,pose)
        rgb = transform(optical,self.adapter.rgb_from_depth)
        k = self.adapter.kr
        pixels = rgb[:,:2]/np.maximum(rgb[:,2,None],1e-9)*np.diag(k)[:2]+k[:2,2]-.5
        mode = self.grid.config['development']['rgb']
        visible &= ((rgb[:,2]>0) & (pixels>=1).all(1) &
                    (pixels<[mode['width']-2,mode['height']-2]).all(1))
        feature_count = int(visible.sum())
        feature_support = (min(1.,feature_count/self.settings['strong_feature_count'])
                           if feature_count>=self.settings['minimum_feature_count'] else 0.)
        depth_support = (min(1.,max(0.,float(eigenvalues[0]))/self.settings['strong_depth_eigenvalue'])
                         if len(ids)>=self.settings['minimum_depth_samples'] else 0.)
        result = dict(available=True,support=max(feature_support,depth_support),
            visible_historical_features=feature_count,predicted_depth_samples=len(ids),
            predicted_se2_eigenvalues=eigenvalues.tolist(),
            prediction_is_localization_acceptance=False,prediction_writes_free_space=False)
        self.cache[key] = result
        return result

    def path_support(self, pose, commands, reserve_yaw_rad=0.):
        current=getattr(self,'current_frame_view',None)
        live_support=current.path_support(pose,commands) if current is not None else 1.
        if not self.available:
            return live_support  # Historical absence is neutral, not a measured constraint.
        cursor = np.asarray(pose,float).copy()
        minimum = live_support
        for command,duration in commands:
            count = max(1,int(math.ceil(abs(command[0])*duration/self.settings['translation_sample_m'])),
                        int(math.ceil(abs(command[1])*duration/self.settings['yaw_sample_rad'])))
            for t in np.linspace(0,duration,count+1)[1:]:
                minimum = min(minimum,self.assess(advance(cursor,command,t))['support'])
            cursor = advance(cursor,command,duration)
        if reserve_yaw_rad:
            count = int(math.ceil(reserve_yaw_rad/self.settings['yaw_sample_rad']))
            for offset in np.linspace(-reserve_yaw_rad,reserve_yaw_rad,2*count+1):
                q = cursor.copy()
                q[2] += offset
                minimum = min(minimum,self.assess(q)['support'])
        return minimum
