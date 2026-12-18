"""Small MPPI controller with exact selected-trajectory and braking validation.

This is our NumPy implementation, not the Nav2 plugin. Sampled costs rank
candidate differential-drive controls; the shared rectangular checker validates
the final command trajectory before any command is returned.
"""
import math
import numpy as np
from .curvature_map import ArcChecker,advance


def wrap(value):return np.arctan2(np.sin(value),np.cos(value))


class PredictiveController:
    def __init__(self,config):
        self.config=config;self.p=config["curvature"];self.reset()

    def reset(self):
        self.rng=np.random.default_rng(20261020);self.nominal=None;self.last_command=np.zeros(2)
        self.preview=np.empty((0,3));self.info={}

    def rollout(self,start,desired):
        n,h,_=desired.shape;poses=np.empty((n,h,3));velocities=np.empty_like(desired)
        q=np.tile(start,(n,1));previous=np.tile(self.last_command,(n,1))
        dt=self.p["controller_dt_s"]
        accel=np.array([self.config["execution"]["linear_acceleration_m_s2"],self.config["execution"]["angular_acceleration_rad_s2"]])
        for k in range(h):
            current=previous+np.clip(desired[:,k]-previous,-accel*dt,accel*dt)
            velocities[:,k]=(previous+current)*.5
            q=advance(q,(velocities[:,k,0],velocities[:,k,1]),dt)
            poses[:,k]=q;previous=current
        return poses,velocities

    def costs(self,grid,poses,controls,path,goal,checker):
        # Uniform samples are only a fast ranking approximation. Exact SAT
        # sweeps below remain the final gate, including thin occupied cells.
        a,b,c,d=self.config["robot"]["footprint_xy_m"];margin=checker.margin
        x,y=np.meshgrid(np.linspace(a-margin,c+margin,9),np.linspace(b-margin,d+margin,7))
        local=np.column_stack((x.ravel(),y.ravel()))
        cs,sn=np.cos(poses[:,:,2]),np.sin(poses[:,:,2])
        points=np.empty((*poses.shape[:2],len(local),2))
        points[...,0]=poses[:,:,None,0]+cs[:,:,None]*local[:,0]-sn[:,:,None]*local[:,1]
        points[...,1]=poses[:,:,None,1]+sn[:,:,None]*local[:,0]+cs[:,:,None]*local[:,1]
        cells=grid.cells(points);inside=grid.inside(cells)
        clipped=np.maximum(0,np.minimum(cells,np.array(grid.seen.shape)-1))
        indices=(clipped[...,0],clipped[...,1])
        occupied=checker.occupied[indices]|~inside
        unknown=~checker.known[indices]
        clearance=checker.clearance[indices].min(axis=2)
        obstacle=occupied.any(axis=2).any(axis=1)*10000.+(unknown.mean(axis=2)>.05).any(axis=1)*1000.
        if len(path)>1:
            segments=path[1:,:2]-path[:-1,:2];length=np.linalg.norm(segments,axis=1)
            fraction=np.sum((poses[:,:,:2][:,:,None,:]-path[:-1,:2])*segments,axis=-1)/np.maximum(length**2,1e-9)
            fraction=np.clip(fraction,0,1)
            projection=path[:-1,:2]+fraction[:,:,:,None]*segments
            distances=np.linalg.norm(poses[:,:,:2][:,:,None,:]-projection,axis=-1)
            closest=distances.argmin(axis=2)
            cross=distances.min(axis=2)
            cumulative=np.r_[0,np.cumsum(length)]
            progress=cumulative[closest]+np.take_along_axis(fraction,closest[:,:,None],axis=2)[:,:,0]*length[closest]
            track=cross[:,-1]*2.+cross.mean(axis=1)*.8-progress[:,-1]*2.5
        else:track=np.zeros(len(poses))
        terminal=goal[:2] if goal is not None else path[-1,:2]
        distance=np.linalg.norm(poses[:,-1,:2]-terminal,axis=1)
        bearing=np.arctan2(terminal[1]-poses[:,-1,1],terminal[0]-poses[:,-1,0])
        # Across the parking point the XY bearing flips by pi. In the docking
        # region keep facing the object instead of turning toward the floor.
        if goal is not None and getattr(self, 'direct_goal_tracking', True):
            near=np.linalg.norm(poses[:,-1,:2]-goal[:2],axis=1)<.4
            bearing=np.where(near,goal[2],bearing)
        heading=np.abs(wrap(bearing-poses[:,-1,2]))
        score=track+2.*distance+.3*heading+obstacle
        score+=.15*np.exp(-np.maximum(clearance-margin,0)/(.08+grid.uncertainty_m)).mean(axis=1)
        score+=.04*np.square(np.diff(controls,axis=1)).sum(axis=(1,2))
        score+=.15*np.maximum(-controls[:,:,0],0).mean(axis=1)
        return score

    def command(self,grid,pose,path,goal=None):
        path=np.asarray(path,float).reshape(-1,3);pose=np.asarray(pose,float)
        if not len(path):return np.zeros(2),{"reason":"no_reference_path"}
        p=self.p;n=p["controller_samples"];h=p["controller_steps"];dt=p["controller_dt_s"]
        distances=np.linalg.norm(path[:,:2]-pose[:2],axis=1);nearest=int(distances.argmin())
        safety = self.config.get('navigation_safety', {}).get('enabled', False)
        endpoint_distance = float(np.linalg.norm(path[-1, :2]-pose[:2]))
        remaining_route = (float(np.linalg.norm(path[nearest, :2]-pose[:2]))+
            float(np.linalg.norm(np.diff(path[nearest:, :2], axis=0), axis=1).sum()))
        self.direct_goal_tracking = not safety or remaining_route <= endpoint_distance*1.15+.03
        length=0.;look=path[-1,:2]
        for k in range(nearest+1,len(path)):
            length+=float(np.linalg.norm(path[k,:2]-path[k-1,:2]))
            look=path[k,:2]
            if length>=p["lookahead_m"]:break
        if goal is not None and self.direct_goal_tracking and np.linalg.norm(goal[:2]-pose[:2])<.45:look=goal[:2]
        delta=look-pose[:2];angle=float(wrap(math.atan2(delta[1],delta[0])-pose[2]))
        limit=self.config["execution"]["linear_speed_m_s"]
        if goal is not None:
            remaining=float(np.linalg.norm(goal[:2]-pose[:2]))
            if remaining<p["dock_distance_m"]:limit=min(limit,max(.035,.85*max(0.,remaining-.025)))
        v=limit*max(0.,math.cos(angle))
        w=float(np.clip(2*max(v,.12)*math.sin(angle)/max(np.linalg.norm(delta),.2),-.7,.7))
        if abs(angle)>1.15:v=0.;w=float(np.clip(1.3*angle,-.7,.7))
        if goal is not None and self.direct_goal_tracking and remaining<.4:
            forward=np.array([math.cos(pose[2]),math.sin(pose[2])])
            lateral=float(np.cross(forward,delta))
            heading=float(wrap(goal[2]-pose[2]))
            v=float(np.clip(.9*(delta@forward),-.10,limit))*max(0.,math.cos(heading))
            w=float(np.clip(1.5*heading+1.2*lateral,-.5,.5))
            angle=heading
        guide=np.tile([v,w],(h,1))
        if goal is not None and self.direct_goal_tracking and remaining<.4 and abs(lateral)<.06:
            # Once aligned with the center, use signed longitudinal feedback
            # for the last centimeters. Sampling full-horizon trajectories
            # here otherwise rewards excursions that happen to end closer.
            checker=ArcChecker(grid)
            following=self.last_command+np.clip(guide[0]-self.last_command,
                -np.array([.6,1.5])*.1,np.array([.6,1.5])*.1)
            if checker.controls(pose,following[None],.25):
                self.preview=np.array([advance(pose,following,t) for t in np.linspace(0,.25,4)])
                self.last_command=following.copy();self.nominal=None
                self.info={'reason':'center_docking_feedback','candidates_checked':1,
                           'speed_limit_m_s':limit,'sweep_check':checker.last_reason,'lookahead_xy':look.tolist()}
                return following,self.info
        if self.nominal is None:self.nominal=guide.copy()
        else:self.nominal=np.vstack((self.nominal[1:],guide[-1]))*.4+guide*.6
        checker=ArcChecker(grid);best=None;best_score=math.inf;checked=0
        for iteration in range(p["controller_iterations"]):
            noise=self.rng.normal(size=(n,h,2))*np.array([.10,.38])
            noise[:,1:]=.7*noise[:,:-1]+.3*noise[:,1:]
            desired=self.nominal[None]+noise
            desired[0]=guide;desired[1]=self.nominal
            desired[2]=np.tile([0.,float(np.clip(1.5*angle,-.7,.7))],(h,1))
            desired[3]=0.
            # Explicit alternatives ensure a local retreat is available when
            # the forward arc is blocked; reverse is penalized in the cost.
            for index,turn in zip((4,5,6),(0.,-.5,.5)):desired[index]=[-.10,turn]
            desired[:,:,0]=np.clip(desired[:,:,0],-.12,limit)
            desired[:,:,1]=np.clip(desired[:,:,1],-.7,.7)
            poses,velocities=self.rollout(pose,desired)
            costs=self.costs(grid,poses,velocities,path,goal,checker)
            weights=np.exp(-(costs-costs.min())/p["controller_temperature"]);weights/=weights.sum()
            self.nominal=np.sum(desired*weights[:,None,None],axis=0)
            # Validate the MPPI mean as well as ranked sampled controls: an
            # average of collision-free trajectories need not be collision-free.
            proposals=[self.nominal]+[desired[k] for k in np.argsort(costs)[:8]]
            for candidate in proposals:
                q,commands=self.rollout(pose,candidate[None]);score=float(self.costs(grid,q,commands,path,goal,checker)[0])
                checked+=1
                if score>=best_score:continue
                if checker.controls(pose,commands[0],dt):
                    best_score=score;best=(candidate.copy(),q[0].copy())
        if best is None:
            self.nominal=None;self.preview=np.empty((0,3));self.info={"reason":"no_safe_predictive_trajectory","candidates_checked":checked,"sweep_check":checker.last_reason}
            return np.zeros(2),self.info
        self.nominal,self.preview=best
        # The actuator applies the same acceleration limits at 30 Hz.
        following=self.last_command+np.clip(self.nominal[0]-self.last_command,
            -np.array([.6,1.5])*.1,np.array([.6,1.5])*.1)
        # Validate a reachable command prefix and its full braking tail too.
        if not checker.controls(pose,following[None],.25):
            following=np.zeros(2);reason="predictive_prefix_blocked"
        else:reason="continuous_curved_tracking"
        self.last_command=following.copy()
        self.info={"reason":reason,"candidates_checked":checked,"cost":best_score,
                   "speed_limit_m_s":limit,"sweep_check":checker.last_reason,"lookahead_xy":look.tolist()}
        return following,self.info
