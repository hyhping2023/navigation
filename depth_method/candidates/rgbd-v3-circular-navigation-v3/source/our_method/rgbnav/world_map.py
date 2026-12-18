"""Persistent RGB-derived occupancy, semantic value and coverage in an expanding grid.

Unknown cells stay unknown. Observation turns may expose a bounded fraction of
previously unseen chassis corners; those cells are logged as uncertain, never
silently converted into free space. Positive obstacle evidence remains blocking.
"""
import math
import numpy as np
from scipy import ndimage
from .geometry import camera_intrinsics


class WorldMap:
    FIELDS = ("log_odds", "seen", "visits", "semantic_sum", "semantic_weight")

    def __init__(self, config):
        self.config, self.params = config, config["mapping"]
        self.resolution = self.params["resolution_m"]
        self.K = camera_intrinsics(config["camera"])
        self.reset()

    def reset(self):
        n = int(self.params["initial_extent_m"] / self.resolution)
        self.origin = np.array([-n*self.resolution/2]*2)
        for name in self.FIELDS:
            setattr(self, name, np.zeros((n,n), np.float32))
        self.stats, self.time, self._distance = {}, 0., None
        self._semantic_samples = None
        self.last_risk = {}

    def cells(self, xy):
        return np.floor((np.asarray(xy)-self.origin)/self.resolution+1e-7).astype(int)

    def xy(self, cells):
        return self.origin+(np.asarray(cells)+.5)*self.resolution

    def inside(self, cells):
        return ((cells >= 0)&(cells < np.asarray(self.seen.shape))).all(axis=-1)

    def ensure(self, xy):
        cells=self.cells(np.atleast_2d(xy))
        lo=np.minimum(cells.min(0)-4,0)
        hi=np.maximum(cells.max(0)+5-np.array(self.seen.shape),0)
        before=(-np.floor(lo/64)*64).astype(int)
        after=(np.ceil(hi/64)*64).astype(int)
        if not np.any(before+after): return
        if np.max(np.array(self.seen.shape)+before+after) > self.params["max_grid_cells"]:
            raise RuntimeError("Map memory limit reached; no scene boundary was assumed")
        pad=tuple((int(a),int(b)) for a,b in zip(before,after))
        for name in self.FIELDS: setattr(self,name,np.pad(getattr(self,name),pad))
        self.origin-=before*self.resolution
        self._distance=None

    def _indices(self, xy):
        c=self.cells(xy)
        return c[self.inside(c)]

    def footprint(self, xy, yaw, margin=0.):
        a,b,c,d=self.config["robot"]["footprint_xy_m"]
        # Inclusive linspace stays within the actual rectangle at any resolution.
        xs=np.linspace(a-margin,c+margin,int(np.ceil((c-a+2*margin)/(self.resolution*.6)))+1)
        ys=np.linspace(b-margin,d+margin,int(np.ceil((d-b+2*margin)/(self.resolution*.6)))+1)
        x,y=np.meshgrid(xs,ys)
        rotation=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        return np.column_stack((x.ravel(),y.ravel()))@rotation.T+xy

    def layers(self):
        return self.seen>0, self.log_odds>=self.params["occupied_threshold"]

    def update(self, geometry, time_s):
        self.time=time_s
        depth=geometry.depth_m
        h,w=depth.shape
        vv,uu=np.mgrid[0:h:self.params["pixel_stride"],0:w:self.params["pixel_stride"]]
        u,v=uu.ravel(),vv.ravel()
        z=depth[v,u]
        good=np.isfinite(z)&(z>=.10)&(z<=self.params["max_depth_m"])
        u,v,z=u[good],v[good],z[good]
        optical=np.column_stack(((u-self.K[0,2])*z/self.K[0,0],(v-self.K[1,2])*z/self.K[1,1],z))
        camera=geometry.map_from_camera
        xyz=optical@camera[:3,:3].T+camera[:3,3]
        base=geometry.map_from_base
        xy=base[:2,3]
        yaw=math.atan2(base[1,0],base[0,0])
        self.ensure(np.vstack((xy+[-2,-2],xy+[2,2],xyz[:,:2])))
        floor=np.abs(xyz[:,2])<=self.params["floor_tolerance_m"]
        obstacle=(xyz[:,2]>=self.params["obstacle_min_height_m"])&(xyz[:,2]<=self.params["obstacle_max_height_m"])
        endpoints=xyz[floor|obstacle]
        ray_u=u[floor|obstacle]/max(w,1)
        if len(endpoints):
            # Ray projection is evidence about the visible height slab, not a
            # claim that an entire unobserved room is empty.
            t=np.linspace(.015,.985,48)
            rays=camera[None,None,:3,3]+(endpoints[:,None,:]-camera[None,None,:3,3])*t[None,:,None]
            slab=(rays[:,:,2]>=.05)&(rays[:,:,2]<=self.params["obstacle_max_height_m"])
            points=rays[slab,:2]
            pix=np.broadcast_to(ray_u[:,None],slab.shape)[slab]
            cells=self.cells(points)
            valid=self.inside(cells)
            cells,pix=cells[valid],pix[valid]
            flat=np.ravel_multi_index(cells.T,self.seen.shape)
            free=np.unique(flat)
            self._semantic_samples=(cells,pix,np.maximum(.1,1.-np.linalg.norm(points[valid]-xy,axis=1)/6.))
        else:
            free=np.array([],int)
            self._semantic_samples=None
        floor_cells=self._indices(xyz[floor,:2])
        if len(floor_cells): free=np.unique(np.r_[free,np.ravel_multi_index(floor_cells.T,self.seen.shape)])
        hit_cells=self._indices(xyz[obstacle,:2])
        hit=np.array([],int)
        if len(hit_cells):
            unique,count=np.unique(np.ravel_multi_index(hit_cells.T,self.seen.shape),return_counts=True)
            hit=unique[count>=2]
        free=np.setdiff1d(free,hit,assume_unique=True)
        self.log_odds.flat[free]-=self.params["free_update"]
        self.log_odds.flat[hit]+=self.params["hit_update"]
        self.seen.flat[free]=1.;self.seen.flat[hit]=1.
        if hasattr(self,"record_evidence"):self.record_evidence(free,hit,time_s)
        ego=self._indices(self.footprint(xy,yaw))
        self.seen[ego[:,0],ego[:,1]]=1.
        self.log_odds[ego[:,0],ego[:,1]]=np.minimum(self.log_odds[ego[:,0],ego[:,1]],-2.)
        np.clip(self.log_odds,-4.,4.,out=self.log_odds)
        cell=self.cells(xy)
        self.visits[tuple(cell)]+=.1
        self._distance=None
        self.stats={"projected_points":len(xyz),"floor_points":int(floor.sum()),"obstacle_points":int(obstacle.sum()),
                    "observed_area_m2":float((self.seen>0).sum()*self.resolution**2),
                    "grid_shape":list(self.seen.shape),"persistent_evidence":True}

    def add_semantics(self, values, source_time=None):
        if self._semantic_samples is None:return
        cells,u,weights=self._semantic_samples
        bins=np.clip((u*len(values)).astype(int),0,len(values)-1)
        flat=np.ravel_multi_index(cells.T,self.seen.shape)
        # Normalize per-cell contributions so dense image pixels do not swamp
        # sparse views. Values are cosine relevance, not target probabilities.
        count=np.bincount(flat,minlength=self.seen.size)
        den=np.maximum(count[flat],1)
        np.add.at(self.semantic_sum.ravel(),flat,np.asarray(values)[bins]*weights/den)
        np.add.at(self.semantic_weight.ravel(),flat,weights/den)

    def semantic_values(self):
        return np.divide(self.semantic_sum,self.semantic_weight,out=np.zeros_like(self.semantic_sum),where=self.semantic_weight>0)

    def obstacle_distance(self):
        if self._distance is None:
            self._distance=ndimage.distance_transform_edt(~self.layers()[1])*self.resolution
        return self._distance

    def pose_safe(self, xy, yaw, *, origin_xy=None, origin_yaw=None, observation_turn=False):
        known,occupied=self.layers()
        # Obstacle margin and visibility uncertainty are checked separately.
        enlarged=self.cells(self.footprint(xy,yaw,self.config["robot"]["obstacle_margin_m"]))
        body=self.cells(self.footprint(xy,yaw))
        if not self.inside(enlarged).all():return False,"map_boundary",1.
        hits=occupied[enlarged[:,0],enlarged[:,1]].copy()
        unknown=~known[body[:,0],body[:,1]]
        if origin_xy is not None:
            ego=self._indices(self.footprint(origin_xy,origin_yaw))
            ego_flat=np.ravel_multi_index(ego.T,known.shape)
            hits &= ~np.isin(np.ravel_multi_index(enlarged.T,known.shape),ego_flat)
            unknown &= ~np.isin(np.ravel_multi_index(body.T,known.shape),ego_flat)
        fraction=float(unknown.mean())
        self.last_risk={"unknown_body_fraction":fraction,"observation_turn":bool(observation_turn)}
        if hits.any():return False,"observed_obstacle_in_sweep",fraction
        allowed=self.params["scan_unknown_fraction"] if observation_turn else self.params["translation_unknown_fraction"]
        if fraction>allowed:return False,"insufficient_visibility",fraction
        return True,"bounded_visibility_risk" if fraction else "observed_free",fraction

    def sweep(self, xy, yaw, distance=0., angle=0., observation_turn=False):
        n=max(2,int(abs(distance)/(.5*self.resolution))+1,int(abs(angle)/.04)+1)
        direction=np.array([math.cos(yaw),math.sin(yaw)])
        maximum=0.
        for t in np.linspace(0.,1.,n):
            ok,reason,risk=self.pose_safe(xy+direction*distance*t,yaw+angle*t,
                origin_xy=xy,origin_yaw=yaw,observation_turn=observation_turn)
            maximum=max(maximum,risk)
            if not ok:return False,reason,maximum
        return True,"checked_sweep",maximum

    def snapshot(self):
        known,occupied=self.layers()
        return {"known":known,"occupied":occupied,"occupancy_log_odds":self.log_odds,
                "semantic_value":self.semantic_values(),"semantic_confidence":self.semantic_weight,
                "visits":self.visits,"origin":self.origin,"resolution":np.array(self.resolution)}
