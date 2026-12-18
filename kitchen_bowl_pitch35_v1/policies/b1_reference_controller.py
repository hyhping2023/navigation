import math
from kitchen_eval.pilot_actions import Skills, _fit, _orientation
from scipy.spatial.transform import Rotation
from scripts.fridge_ik import zm
from scripts.fridge_ik import LAYOUT, SDKArm
from scipy.optimize import least_squares
import numpy as np


class Reference:
    def __init__(self,obs):
        self.goal=LAYOUT["prep_dock"]
        self.names=obs["joint_names"]
        self.home=np.array(obs["joints"])
        for i,n in enumerate(self.names):
            if "finger_joint" in n: self.home[i]=.038 if n.endswith("1") else 0.
        self.arm=Skills(self.names,self.home,self.goal)
        self.left=SDKArm("left")
        self.indices=self.arm.arm["left"]
        angle=np.deg2rad(27)
        orient=_orientation([1.,0.,0.],[0.,-np.sin(angle),-np.cos(angle)])
        self.arm.poses=self.arm.poses.copy()
        self.arm.poses["grasp"]=_fit(self.left,self.goal,[1.630,.932,.844],orient,self.arm.poses["grasp"])
        self.arm.poses["rise"]=_fit(self.left,self.goal,[1.630,.944,.889],orient,self.arm.poses["rise"])
        self.arm.poses["clear"]=_fit(self.left,self.goal,[1.630,.988,.955],orient,self.arm.poses["clear"])
        self.arm.poses["over_table"]=self.arm.poses["clear"].copy()
        self.arm.poses["table"]=_fit(self.left,self.goal,[1.630,.979,.836],orient,self.arm.poses["clear"])
        self.carry_start=None
        self.cmd=None
        self.nav=0
        self.integral=np.zeros(2)
        self.tucked=self.home.copy()
        right=SDKArm("right")
        indices=[self.names.index("xarm_right_joint"+str(i)) for i in range(1,8)]
        seed=self.home[indices]
        def residual(q):
            pose,links=right.pose(q)
            goal=np.array([.10,-.20,1.08])
            return np.r_[pose[:3,3]-goal,.06*(q-seed),max(0,-.23-links[2,1])*.1]
        self.tucked[indices]=least_squares(residual,seed,bounds=right.bounds).x
        self.waypoints=[]
        self.commands=iter(["reach_bowl","grip","lift","place_table","release","retract"])
        self.elapsed=0
        self.prev=self.tucked.copy()
        self.pause=0

    def action(self,obs):
        x,y,yaw=obs["base_pose"]
        goalx,goaly=self.goal["xy"]
        if self.cmd=="lift" and not self.waypoints and self.carry_start is None:
            self.carry_start=obs["t"]
            self.integral*=0
        rolling=self.carry_start is not None
        if rolling:
            u=min(1.,(obs["t"]-self.carry_start)/7)
            blend=u*u*(3-2*u)
            goalx-=.205*blend
            goaly+=.125*blend
        wp=[(2.08,goaly+.012),(goalx,goaly)][min(self.nav,1)]
        dx,dy=wp[0]-x,wp[1]-y
        dyaw=math.atan2(math.sin(-math.pi/2-yaw),math.cos(-math.pi/2-yaw))
        c,s=math.cos(yaw),math.sin(yaw)
        self.integral=np.clip(self.integral+np.array([dx,dy])*obs["dt"],-.08,.08)
        ex,ey=3.2*np.array([dx,dy])+self.integral*1.7
        vx,vy=c*ex+s*ey,-s*ex+c*ey
        norm=math.hypot(dx,dy)
        scale=min(1.,.24/max(math.hypot(vx,vy),1e-6))
        vel=[vx*scale,vy*scale,max(-.5,min(.5,dyaw*2))]
        if obs["t"]<1.8:
            return {"joints":(self.home+(self.tucked-self.home)*min(1,(obs["t"]+.2)/1.6)).tolist()}
        if self.nav<2:
            if norm<(.033 if self.nav==0 else .007) and abs(dyaw)<.028:
                self.nav+=1
                self.integral*=0
            if obs["t"]>30: return {"done":True}
            return {"joints":self.tucked.tolist(),"base_velocity":vel}
        in_transfer=rolling and obs["t"]<self.carry_start+8.5
        if not self.waypoints and not in_transfer:
            try:
                cmd=next(self.commands)
            except StopIteration:
                return {"done":True}
            self.cmd=cmd
            speed=2.2 if cmd in ("lift","place_table") else 1.4 if cmd in ("grip","release") else 1.
            self.waypoints=[(round(count*speed),q.copy()) for count,q in self.arm.target(cmd,np.array(obs["joints"]))]
        if in_transfer:
            q=self.prev.copy()
        else:
            count,goal=self.waypoints[0]
            self.elapsed+=round(120*obs["dt"])
            frac=min(1.,self.elapsed/count)
            smooth=frac*frac*(3-2*frac)
            q=self.prev+(goal-self.prev)*smooth
            if frac>=1:
                self.waypoints.pop(0)
                self.prev=goal.copy()
                self.elapsed=0
        # Compensate the measured SE(2) base error in the end-effector frame.
        arm=q[self.indices].copy()
        ref=self.left.pose(arm)[0]
        rot=Rotation.from_euler("z",yaw)
        target=rot.inv().apply(zm(-90)@ref[:3,3]+[goalx-x,goaly-y,0.])
        R=rot.inv().as_matrix()@zm(-90)@ref[:3,:3]
        def error(v):
            actual=self.left.pose(v)[0]
            return np.r_[actual[:3,3]-target,.07*Rotation.from_matrix(R.T@actual[:3,:3]).as_rotvec(),.001*(v-arm)]
        q[self.indices]=least_squares(error,arm,bounds=self.left.bounds,max_nfev=12).x
        # Maintain the calibrated dock using measured odometry only.
        return {"joints":q.tolist(),"base_velocity":vel}

instance=None

def act(obs):
    global instance
    if obs["reset"]: instance=Reference(obs)
    return instance.action(obs)
