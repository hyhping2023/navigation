"""Recent RGB geometry for local safety; accumulated VO drift remains a soft cost."""
import math
import numpy as np
from .robust_map import RobustMap,FootprintChecker


def advance(pose,velocity,duration):
    """Exact constant-twist differential-drive integration, including reverse."""
    pose=np.asarray(pose,float);v,w=velocity
    turn=w*duration;middle=pose[...,2]+turn*.5
    length=v*duration*np.sinc(turn/(2*np.pi))
    return np.stack((pose[...,0]+length*np.cos(middle),pose[...,1]+length*np.sin(middle),
                     np.arctan2(np.sin(pose[...,2]+turn),np.cos(pose[...,2]+turn))),axis=-1)


class CurvatureMap(RobustMap):
    FIELDS=RobustMap.FIELDS+("recent_evidence","evidence_time")

    @property
    def motion_margin(self):
        return float(self.config["robot"]["obstacle_margin_m"]+self.config["curvature"]["local_geometry_margin_m"])

    def record_evidence(self,free,hit,time_s):
        # Two independently rendered free observations are required to replace
        # old occupancy. Unknown regions never erase positive evidence.
        free=np.asarray(free,dtype=np.int64);hit=np.asarray(hit,dtype=np.int64)
        self.recent_evidence.flat[free]=np.minimum(-1.,self.recent_evidence.flat[free]-1.)
        self.recent_evidence.flat[hit]=2.
        self.evidence_time.flat[np.r_[free,hit]]=time_s+.000001

    def layers(self):
        known,occupied=super().layers()
        if not hasattr(self,"recent_evidence"):return known,occupied
        occupied=occupied.copy()
        fresh=(self.evidence_time>0)&(self.time-self.evidence_time<=self.config["curvature"]["local_evidence_age_s"])
        occupied[fresh&(self.recent_evidence<=-2.)]=False
        occupied[fresh&(self.recent_evidence>0)]=True
        return known,occupied

    def snapshot(self):
        result=super().snapshot()
        result.update(recent_evidence=self.recent_evidence,evidence_time=self.evidence_time,
                      global_drift_soft_margin_m=np.array(self.config["robot"]["obstacle_margin_m"]+self.uncertainty_m))
        return result


class ArcChecker(FootprintChecker):
    def pose(self,xy,yaw,kind='move'):
        result=super().pose(xy,yaw,kind)
        refinement=getattr(self.grid,'ray_refinement',None)
        if result[0] or result[1]!='observed_obstacle_in_sweep' or refinement is None:
            return result
        valid=bool(self.batch_poses([[*xy,yaw]],kind=kind)[0])
        if not valid:return result
        body=self.cells_under_body(np.asarray(xy),yaw,0.)
        risk=float((~self.known[tuple(body.T)]).mean())
        return True,'current_and_independent_C1_polygon_free',risk

    def batch_poses(self, poses, *, margin=None, require_known=False, kind='move'):
        """Vectorized version of the same rectangle/cell SAT, without rounding poses.

        This is a broad batch, not point sampling: every cell intersecting the
        padded rectangle is tested, including its full area and map boundaries.
        """
        q=np.asarray(poses,float).reshape(-1,3);g=self.grid
        margin=self.margin if margin is None else margin
        a,b,c,d=g.config['robot']['footprint_xy_m']
        radius=math.hypot(max(abs(a),abs(c))+margin,max(abs(b),abs(d))+margin)
        reach=int(math.ceil(radius/g.resolution))+1
        xx,yy=np.meshgrid(np.arange(-reach,reach+1),np.arange(-reach,reach+1),indexing='ij')
        offsets=np.column_stack((xx.ravel(),yy.ravel()))
        cells=g.cells(q[:,:2])[:,None,:]+offsets
        delta=g.xy(cells)-q[:,None,:2]
        cs,sn=np.cos(q[:,2])[:,None],np.sin(q[:,2])[:,None]
        u=delta[:,:,0]*cs+delta[:,:,1]*sn
        v=-delta[:,:,0]*sn+delta[:,:,1]*cs
        half=g.resolution*.5*(abs(cs)+abs(sn))
        def under(pad):
            # Match cells_under_body's world AABB as well as its local axes.
            corners=np.array([[a-pad,b-pad],[a-pad,d+pad],[c+pad,b-pad],[c+pad,d+pad]])
            px=q[:,None,0]+cs*corners[:,0]-sn*corners[:,1]
            py=q[:,None,1]+sn*corners[:,0]+cs*corners[:,1]
            lo=g.cells(np.column_stack((px.min(1),py.min(1))))
            hi=g.cells(np.column_stack((px.max(1),py.max(1))))
            box=((cells>=lo[:,None,:])&(cells<=hi[:,None,:])).all(2)
            body=box&(u>=a-pad-half)&(u<=c+pad+half)&(v>=b-pad-half)&(v<=d+pad+half)
            return body,g.inside(lo)&g.inside(hi)
        padded,boundary=under(margin);inside=g.inside(cells)
        clipped=np.clip(cells,0,np.asarray(g.seen.shape)-1);indices=tuple(np.moveaxis(clipped,-1,0))
        occupied=self.occupied[indices]
        collision=(padded&(occupied|~inside)).any(1)
        refinement=getattr(g,'ray_refinement',None)
        if refinement is not None and refinement.current is not None and refinement.prior() is not None:
            for index in np.flatnonzero(collision&boundary):
                selected=cells[index][padded[index]&inside[index]&occupied[index]]
                if refinement.body_cells_free(g,q[index],selected,margin):collision[index]=False
        if require_known:
            risk=(padded&(~self.known[indices]|~inside)).any(1)
            return boundary&~collision&~risk
        body,body_boundary=under(0.)
        risk=(body&~self.known[indices]).sum(1)/np.maximum(1,body.sum(1))
        allowed=g.params['scan_unknown_fraction'] if kind=='turn' else g.params['translation_unknown_fraction']
        return boundary&body_boundary&~collision&(risk<=allowed)

    def motion(self,pose,velocity,duration,*,observation=False):
        v,w=np.asarray(velocity,float)
        n=max(2,int(np.ceil(abs(v)*duration/(self.grid.resolution*.4)))+1,
              int(np.ceil(abs(w)*duration/.03))+1)
        maximum=0.
        kind="turn" if observation or abs(v)<1e-8 else "move"
        if self.grid.config.get('hierarchical',{}).get('enabled'):
            poses=np.array([advance(pose,(v,w),t) for t in np.linspace(0.,duration,n)])
            ok=bool(self.batch_poses(poses,kind=kind).all())
            self.last_reason='checked_curved_sweep' if ok else 'batch_rectangular_sweep_blocked'
            return ok
        for t in np.linspace(0.,duration,n):
            q=advance(pose,(v,w),t)
            ok,why,risk=self.pose(q[:2],q[2],kind)
            maximum=max(maximum,risk)
            if not ok:
                self.last_reason,self.last_risk=why,maximum
                return False
        self.last_reason,self.last_risk="checked_curved_sweep",maximum
        return True

    def controls(self,pose,velocities,dt,*,brake=True):
        q=np.array(pose,float)
        for velocity in velocities:
            if not self.motion(q,velocity,dt):return False
            q=advance(q,velocity,dt)
        if brake and len(velocities):
            velocity=np.array(velocities[-1],float)
            limits=self.grid.config["execution"]
            decel=np.array([limits["linear_acceleration_m_s2"],limits["angular_acceleration_rad_s2"]])
            for _ in range(50):
                if np.max(abs(velocity))<1e-8:break
                following=np.sign(velocity)*np.maximum(0.,abs(velocity)-decel*.05)
                average=(velocity+following)*.5
                if not self.motion(q,average,.05):return False
                q=advance(q,average,.05);velocity=following
        return True
