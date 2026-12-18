"""One shared footprint and heuristic uncertainty budget for planning/execution."""
import math
import numpy as np
from .world_map import WorldMap


class RobustMap(WorldMap):
    def reset(self):
        super().reset()
        self.travel=0.;self.yaw_travel=0.;self.previous_pose=None;self.translation_anchor=None
        self.uncertainty_m=float(self.config["robust_mapping"]["initial_uncertainty_m"])

    @property
    def motion_margin(self):
        return float(self.config["robot"]["obstacle_margin_m"]+self.uncertainty_m)

    def update(self,geometry,time_s):
        pose=geometry.map_from_base
        xy=pose[:2,3];yaw=math.atan2(pose[1,0],pose[0,0])
        if self.previous_pose is not None:
            p,a=self.previous_pose
            self.yaw_travel+=abs(math.atan2(math.sin(yaw-a),math.cos(yaw-a)))
        if self.translation_anchor is None:self.translation_anchor=xy.copy()
        displacement=float(np.linalg.norm(xy-self.translation_anchor))
        if displacement>=self.config["robust_mapping"]["translation_accumulation_step_m"]:
            self.travel+=displacement;self.translation_anchor=xy.copy()
        self.previous_pose=(xy.copy(),yaw)
        p=self.config["robust_mapping"]
        self.uncertainty_m=min(p["max_uncertainty_m"],p["initial_uncertainty_m"]+
            p["translation_drift_fraction"]*self.travel+p["rotation_drift_m_per_rad"]*self.yaw_travel)
        super().update(geometry,time_s)
        self.stats.update(heuristic_pose_uncertainty_m=self.uncertainty_m,
            effective_obstacle_margin_m=self.motion_margin,uncertainty_is_calibrated_probability=False)

    def snapshot(self):
        result=super().snapshot()
        result.update(pose_uncertainty_m=np.array(self.uncertainty_m),motion_margin_m=np.array(self.motion_margin))
        return result


class FootprintChecker:
    """Exact sampled rectangular sweeps; used by A* and by the live follower.

    Rectangle/cell intersection uses all four separating axes, so occupied
    cells have their full area without applying a second inflation margin.
    The same sampling, margin and unknown-space limits apply to both consumers.
    """
    def __init__(self,grid):
        self.grid=grid
        self.known,self.occupied=grid.layers()
        self.margin=getattr(grid,"motion_margin",grid.config["robot"]["obstacle_margin_m"])
        self.offsets={};self.cache={}
        self.clearance=grid.obstacle_distance()
        self.last_reason="unchecked";self.last_risk=0.

    def points(self,yaw,margin):
        key=(round(yaw,7),round(margin,5))
        if key not in self.offsets:self.offsets[key]=self.grid.footprint(np.zeros(2),yaw,margin)
        return self.offsets[key]

    def cells_under_body(self,xy,yaw,margin):
        g=self.grid;a,b,c,d=g.config["robot"]["footprint_xy_m"]
        a,b,c,d=a-margin,b-margin,c+margin,d+margin
        cs,sn=math.cos(yaw),math.sin(yaw)
        rotation=np.array([[cs,-sn],[sn,cs]])
        corners=np.array([[a,b],[a,d],[c,b],[c,d]])@rotation.T+xy
        lo,hi=g.cells(corners.min(0)),g.cells(corners.max(0))
        if not(g.inside(lo) and g.inside(hi)):return None
        xx,yy=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1),indexing="ij")
        cells=np.column_stack((xx.ravel(),yy.ravel()))
        local=(g.xy(cells)-xy)@rotation
        projected_half=g.resolution*.5*(abs(cs)+abs(sn))
        hit=(local[:,0]>=a-projected_half)&(local[:,0]<=c+projected_half)&(local[:,1]>=b-projected_half)&(local[:,1]<=d+projected_half)
        return cells[hit]

    def pose(self,xy,yaw,kind="move"):
        key=(round(float(xy[0]),5),round(float(xy[1]),5),round(float(yaw),6),kind)
        if key in self.cache:return self.cache[key]
        g=self.grid
        enlarged=self.cells_under_body(xy,yaw,self.margin)
        body=self.cells_under_body(xy,yaw,0.)
        risk=1.
        if enlarged is None or body is None:result=(False,"map_boundary",risk)
        elif self.occupied[enlarged[:,0],enlarged[:,1]].any():result=(False,"observed_obstacle_in_sweep",risk)
        else:
            risk=float((~self.known[body[:,0],body[:,1]]).mean())
            allowed=g.params["scan_unknown_fraction"] if kind=="turn" else g.params["translation_unknown_fraction"]
            result=(risk<=allowed,"checked_footprint" if risk<=allowed else "insufficient_visibility",risk)
        self.cache[key]=result
        return result

    def sweep(self,start,*,distance=0.,angle=0.):
        if abs(distance*angle)>1e-12:raise ValueError("Rotation and translation must be separate")
        xy=np.asarray(start[:2],float);yaw=float(start[2])
        n=max(2,int(np.ceil(abs(distance)/(self.grid.resolution*.45)))+1,int(np.ceil(abs(angle)/.035))+1)
        maximum=0.;kind="turn" if abs(angle)>1e-9 else "move"
        direction=np.array([math.cos(yaw),math.sin(yaw)])
        for t in np.linspace(0.,1.,n):
            ok,reason,risk=self.pose(xy+direction*distance*t,yaw+angle*t,kind)
            maximum=max(maximum,risk)
            if not ok:
                self.last_reason,self.last_risk=reason,maximum
                return False
        self.last_reason,self.last_risk="checked_sweep",maximum
        return True
