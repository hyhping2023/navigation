"""Incremental stage-2 recovery; preserve the first revision and its failures."""
import math
from copy import deepcopy
from collections import OrderedDict
import cv2
import numpy as np
from .stage2_rgbd import Stage2Policy,load_stage2
from .three_stage import StaticVisibilityMap,BodySweep3D
from rgbdnav.contracts import transform
from rgbdnav.planning import advance,wrap


def load_incremental():
    config=deepcopy(load_stage2());s=config['development']['stage2_navigation']
    s.update(revision='rgbd-stage2-v2',observation_angles_rad=[.06,-.06,.10,-.10,.16,-.16,.24,-.24,.35,-.35,.65,-.65,1.,-1.],
             max_observation_views=12,one_observation_limit_s=8.,zero_command_timeout_s=8.)
    return config


class RectangleProofCache:
    """Cache exact minimum filters of the same immutable measured depth frame.

    This caches image calculations, not body certificates or free-space labels.
    Keys are the monotonically increasing source sequence and rectangle shape.
    """
    def __init__(self,limit=256):
        self.filters=OrderedDict();self.limit=limit;self.safe_sequence=None;self.safe=None
        self.hits=0;self.misses=0

    def proof(self,points,camera_from_map,depth,camera,settings,xy_size,z_size,sequence):
        if not len(points):return np.zeros(0,bool)
        k=np.asarray(camera['K']);low=np.full((len(points),2),np.inf);high=-low.copy()
        minimum_z=np.full(len(points),np.inf);maximum_z=-minimum_z.copy()
        for x in [-.5,.5]:
            for y in [-.5,.5]:
                for z in [-.5,.5]:
                    p=transform(points+[x*xy_size,y*xy_size,z*z_size],camera_from_map)
                    optical=p[:,2];uv=p[:,:2]/np.maximum(optical[:,None],1e-8)*np.diag(k)[:2]+k[:2,2]-camera['pixel_center_offset']
                    low=np.minimum(low,uv);high=np.maximum(high,uv);minimum_z=np.minimum(minimum_z,optical);maximum_z=np.maximum(maximum_z,optical)
        h,w=depth.shape
        good=(minimum_z>=camera['depth_min_m'])&(maximum_z<=settings['integration_max_depth_m'])&(low>=0).all(1)&(high<=[w-1,h-1]).all(1)
        ids=np.flatnonzero(good)
        if not len(ids):return good
        first=np.floor(low[ids]).astype(int);last=np.ceil(high[ids]).astype(int);span=last-first+1
        minimum=np.zeros(len(ids))
        for width,height in np.unique(span,axis=0):
            key=(int(sequence),int(width),int(height));pooled=self.filters.get(key)
            if pooled is None:
                if self.safe_sequence!=sequence:
                    valid=np.isfinite(depth)&(depth>=camera['depth_min_m'])&(depth<=camera['depth_max_m'])
                    self.safe=np.where(valid,depth,0).astype(np.float32);self.safe_sequence=sequence
                pooled=cv2.erode(self.safe,np.ones((height,width),np.uint8),anchor=(0,0),borderType=cv2.BORDER_CONSTANT,borderValue=0)
                self.filters[key]=pooled;self.misses+=1
                while len(self.filters)>self.limit:self.filters.popitem(last=False)
            else:
                self.filters.move_to_end(key);self.hits+=1
            selected=(span==[width,height]).all(1);minimum[selected]=pooled[first[selected,1],first[selected,0]]
        error=settings['depth_error_constant_m']+settings['depth_error_quadratic_m']*minimum**2
        good[ids]=minimum-error>maximum_z[ids]
        return good


class CachedStaticMap(StaticVisibilityMap):
    def __init__(self,c):
        super().__init__(c);self.rectangle_cache=RectangleProofCache()

    def fine_certified(self,keys,points):
        result=np.zeros(len(keys),bool);needed=[]
        for i,key in enumerate(map(tuple,keys)):
            cached=self.fine_free.get(key)
            if cached and self.time-cached[0]<=self.dev['static_memory_max_s'] and self.pose_budget-cached[1]<=self.dev['static_pose_budget_m']:result[i]=True
            elif self.fine_rejected.get(key)!=self.revision:needed.append(i)
        if not needed:return result
        ids=np.array(needed);counts=np.zeros(len(ids),np.int16);oldest=np.full(len(ids),np.inf);budget=np.full(len(ids),np.inf)
        for timestamp,source_budget,sequence,camera_from_map,depth in reversed(self.archive):
            if self.pose_budget-source_budget>self.dev['static_pose_budget_m']:continue
            pending=np.flatnonzero(counts<2)
            if not len(pending):break
            good=self.rectangle_cache.proof(points[ids[pending]],camera_from_map,depth,self.camera,self.p,self.resolution/4,self.z_resolution/2,sequence)
            selected=pending[good];counts[selected]+=1;oldest[selected]=timestamp;budget[selected]=source_budget
        for j,i in enumerate(ids):
            key=tuple(keys[i])
            if counts[j]>=2:self.fine_free[key]=(float(oldest[j]),float(budget[j]));result[i]=True
            else:self.fine_rejected[key]=self.revision
        self.fine_queries+=len(ids)
        return result


class IncrementalStage2Policy(Stage2Policy):
    def __init__(self,config,category,detector=None,peek_side=0):
        super().__init__(config,category,detector,peek_side)
        self.grid=CachedStaticMap(config);self.checker=BodySweep3D(self.grid)
        self.zero_command_since=None

    def set_goal(self,category):
        super().set_goal(category);self.zero_command_since=None

    def _view_gain(self,pose,points,goal):
        gain=super()._view_gain(pose,points,goal)
        # Sparse predicted probes cannot veto a certified diagnostic view.
        # A positive floor ranks a bounded fallback; it is never map evidence.
        return gain+.001

    def _begin_view(self,frame,pose,stopped,goal,reason):
        # The parent deduplicates views at 0.20 rad; use a smaller equivalence
        # band for incremental views, while retaining each real visited pose.
        old=self.visited_views
        candidates=[]
        for delta in self.settings['observation_angles_rad']:
            yaw=wrap(pose[2]+delta)
            if not any(np.linalg.norm(pose[:2]-q[:2])<.12 and abs(wrap(yaw-q[2]))<.025 for q in old):
                candidates.append(delta)
        angles=self.settings['observation_angles_rad']
        self.settings['observation_angles_rad']=candidates;self.visited_views=[]
        try:return super()._begin_view(frame,pose,stopped,goal,reason)
        finally:
            self.visited_views=old+self.visited_views;self.settings['observation_angles_rad']=angles

    def _short_3d_prefix(self,pose,goal):
        bearing=math.atan2(goal[1]-pose[1],goal[0]-pose[0]);error=wrap(bearing-pose[2])
        actions=[]
        for v in [.015,.025,.05]:
            for w in [float(np.clip(error*1.5,-.25,.25)),0.,-.25,.25]:
                q=advance(pose,[v,w],.4)
                cost=np.linalg.norm(q[:2]-goal[:2])+.12*abs(wrap(bearing-q[2]))
                actions.append((cost,np.array([v,w])))
        for _,command in sorted(actions,key=lambda x:x[0]):
            if self._gate(pose,command):return command
        return None

    def _travel(self,frame,pose,stopped):
        command=super()._travel(frame,pose,stopped)
        if self.stage2_failure:return command
        if self.status=='stage2_no_certified_observation_pose':
            # A conservative 2D column boundary cannot reject a 3D-certified
            # prefix through the actual body shape. Never follow a rejected P.
            status=self.goal_assessment['status']
            if status=='certified_endpoint':goal=self.target.goal()
            elif status=='pending_depth_evidence':
                goal=self.target.goal().copy();goal[:2]+=self.target.fix['normal']*self.settings['observation_standoff_extra_m']
            else:
                goals=self.corridor_goals(pose);goal=max(goals,key=lambda x:x[0])[1]if goals else None
            if goal is not None:
                candidate=self._short_3d_prefix(pose,goal)
                if candidate is not None:
                    self.status='stage2_3d_certified_incremental_prefix';command=candidate
        if np.any(command):self.zero_command_since=None
        elif self.zero_command_since is None:self.zero_command_since=frame.time_s
        elif frame.time_s-self.zero_command_since>=self.settings['zero_command_timeout_s']:
            self.stage2_failure='stage2_recovery_zero_command_timeout';self.status=self.stage2_failure;self.terminal=True
        return command

    def step_native(self,frame,applied_vw=(0.,0.)):
        result=super().step_native(frame,applied_vw)
        result.update(exact_rectangle_filter_cache=dict(hits=self.grid.rectangle_cache.hits,misses=self.grid.rectangle_cache.misses),
                      incremental_3d_prefix_fallback=True)
        return result
