"""Public Femto RGB-D bottle pick and place, with SDK kinematics and jaw feedback."""
import json
import sys

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from policies.u2_push import Arm, decoded


def locate(rgb, depth, intrinsics, optical_to_base):
    fx,fy,cx,cy = intrinsics
    yy,xx = np.indices(depth.shape)
    tf = np.asarray(optical_to_base)
    rays = np.stack(((xx-cx)/fx,(yy-cy)/fy,np.ones_like(depth)),axis=-1) @ tf[:3,:3].T
    cloud = tf[:3,3] + depth[...,None]*rays
    ok = np.isfinite(depth) & (depth>.08) & (depth<1.5)
    r,g,b = rgb.astype(float).transpose(2,0,1)
    blue = (b>1.48*r+5) & (b>1.15*g+3) & (b>16)
    labels,_ = ndimage.label(ndimage.binary_dilation(blue, iterations=2))
    size=np.bincount(labels[blue].ravel())
    if len(size)<2: raise ValueError("no visible blue frame")
    marker=blue & (labels==1+np.argmax(size[1:]))
    z=cloud[ok & marker,2]
    if len(z)<12: raise ValueError("frame lacks registered depth")
    surface=float(np.median(z))
    # Frame is planar. Its image can be cropped at an edge, so fit the four
    # parallel edges in metric XY using the rays of all visible blue pixels.
    ray=rays[marker]
    valid=np.abs(ray[:,2])>.05
    pts=(tf[:3,3]+ray[valid]*((surface-tf[2,3])/ray[valid,2])[:,None])[:,:2]
    best=None
    for angle in np.linspace(-np.pi/4,np.pi/4,181):
        c,s=np.cos(angle),np.sin(angle)
        axes=np.array([[c,-s],[s,c]])
        coords=pts @ axes
        lo,hi=np.percentile(coords,[1,99],axis=0)
        dist=np.minimum(np.abs(coords-lo),np.abs(coords-hi)).min(axis=1)
        loss=np.median(dist) + .03*abs(np.diff(hi-lo)[0])
        if best is None or loss<best[0]:
            best=(loss,axes @ ((lo+hi)/2),hi-lo)
    _,dest,span=best
    if min(span)<.09 or max(span)>.28: raise ValueError("blue frame metric fit failed")
    h=cloud[:,:,2]-surface
    objects=ok & (h>.033) & (h<.24) & (cloud[:,:,0]>.15) & (cloud[:,:,0]<.92)
    # Dark upright bottle components are extracted in metric XY. Fit their
    # circular cross section using multiple heights, rejecting flat faces.
    dark=objects & (np.max(rgb,axis=2)<85) & (np.max(rgb,axis=2).astype(float)-np.min(rgb,axis=2)<38)
    points=cloud[dark]
    if len(points)<35: raise ValueError("missing bottle surface")
    xy=points[:,:2]; low=xy.min(axis=0); grid=np.floor((xy-low)/.008).astype(int)
    occupied=np.zeros(grid.max(axis=0)+1,bool); occupied[tuple(grid.T)]=True
    comps,_=ndimage.label(ndimage.binary_dilation(occupied,iterations=1))
    group=comps[tuple(grid.T)]
    candidates=[]
    for value in np.unique(group):
        item=points[group==value]
        if len(item)<50 or np.ptp(item[:,2])<.055: continue
        # A vertical cylinder projects an approximately circular arc in XY.
        itemxy=item[:,:2]
        mean=np.median(itemxy,axis=0)
        init=mean+.022*(mean-tf[:2,3])/max(np.linalg.norm(mean-tf[:2,3]),.001)
        def residual(v):
            return np.linalg.norm(itemxy-v[:2],axis=1)-v[2]
        fit=least_squares(residual,np.r_[init,.024],bounds=([-2,-2,.014],[2,2,.049]),loss="soft_l1",f_scale=.001)
        radius=fit.x[2]; err=np.abs(residual(fit.x)); cover=np.percentile(err,80)
        if cover>.004 or not .015<radius<.048:continue
        candidates.append((cover+.025*abs(radius-.024),fit.x[:2],radius,np.percentile(item[:,2],95),len(item)))
    if not candidates:raise ValueError("visible surfaces lack a vertical cylindrical fit")
    _,center,radius,top,count=min(candidates,key=lambda x:x[0])
    lateral=(cloud[:,:,1]>min(center[1],dest[1])) & (cloud[:,:,1]<max(center[1],dest[1]))
    neutral=objects & lateral & (r>75) & (np.ptp(rgb.astype(float),axis=2)<30)
    obstacle=cloud[neutral,0]
    front=float(np.percentile(obstacle,2)) if len(obstacle)>30 else float("inf")
    table_points=cloud[ok & (np.abs(h)<.004) & (np.abs(cloud[:,:,1])<.48),0]
    if len(table_points)<30:raise ValueError("insufficient measured tabletop")
    return dict(bottle=center, radius=radius, visible_top=top, support=surface,
                table_front=float(np.percentile(table_points,2)),
                destination=dest, obstruction_front=front, fit_points=count)


def solve(arm,q,target,axis,limits,seed,orientation_weight=.045,avoid_torso=True,held_rotation=None):
    # Keep the finger-closing axis horizontal while approaching the bottle.
    def residual(x):
        pose,links=arm.pose(x)
        side=np.sign(links[0,1])
        # Samples along upper arm and elbow must clear the SDK torso on the
        # outboard side or forward of the front plate.
        samples=np.vstack((links[2],.5*(links[2]+links[3]),links[3]))
        clearance=np.maximum(samples[:,0]-.155,side*samples[:,1]-.145)
        aim=np.r_[orientation_weight*(pose[:3,2]-axis),.05*pose[2,1]]
        if held_rotation is not None:
            aim=.12*(pose[:3,:3]-held_rotation).ravel()
        return np.r_[pose[:3,3]-target,aim,1.5*np.minimum(clearance,0)*avoid_torso,.0015*(x-q)]
    sols=[]
    for guess in [seed,q]:
        fit=least_squares(residual,np.clip(guess,limits[:,0]+1e-6,limits[:,1]-1e-6),
                          bounds=(limits[:,0],limits[:,1]),max_nfev=100)
        sols.append(fit)
        if np.linalg.norm(fit.fun[:3])<.006 and np.linalg.norm(fit.fun[3:7])<.012:break
    return min(sols,key=lambda f:f.cost).x


class Policy:
    def __init__(self):
        self.phase=0
        self.plan=[]
        self.seed=None
        self.ticks=0
        self.held_rotation=None

    def act(self,o):
        q=np.array(o["q"]); limits=np.array(o["joint_limits"])
        if not self.plan:
            language=o["instruction"]
            if ("左手" in language)==("右手" in language):raise ValueError("one named hand required")
            side="left" if "左手" in language else "right"
            self.arm=Arm(side)
            self.ids=[o["joint_order"].index(f"xarm_{side}_joint{i}") for i in range(1,8)]
            self.jaw=o["joint_order"].index(f"xarm_{side}_finger_joint1")
            v=locate(decoded(o["rgb_jpeg"]),decoded(o["depth_registered_mm_png"])*.001,o["K_rgb"],o["rgb_optical_to_base"])
            xyz=self.arm.pose(q[self.ids])[0][:3,3]
            xy=v["bottle"]; dest=v["destination"]; table=v["support"]
            height=table+np.clip((v["visible_top"]-table)*.70,.08,.145)
            lift=height+.087
            shoulder_y=.15 if side=="left" else -.15
            radial=xy-np.array([0,shoulder_y])
            axis=np.r_[radial/np.linalg.norm(radial),0.]
            self.source_xy=xy.copy()
            self.axis=axis
            # SDK TCP is 65 mm distal to the finger origin; measured pad band
            # is 68–80 mm distal. Advance the pads 9 mm past TCP.
            correction=.009*axis
            take=np.r_[xy,height]-correction
            place=np.r_[dest,height]-correction
            approach=take-.10*axis
            back_x=min(take[0],place[0],v["obstruction_front"]-float(v["radius"])-.025)
            lifted=take.copy();lifted[2]=lift
            drop=place.copy();drop[2]=lift
            self.reset_rotation=self.arm.pose(q[self.ids])[0][:3,:3].copy()
            parked=xyz.copy()
            parked[0]-=.10
            clear=np.array([parked[0],parked[1],height+.032])
            self.plan=[("withdraw",parked,.042),("raise",clear,.042),("align",approach,.042),("insert",take,.042),
                       ("close",take,.004),("lift",lifted,.004),("draw",np.r_[back_x,xy[1],lift],.004),
                       ("transfer",np.r_[back_x,dest[1],lift],.004),("over_frame",drop,.004),
                       ("lower",place,.004),("release",place,.042),("retreat",place-.10*axis,.042)]
            self.plan=[(name,goal.copy(),jaw) for name,goal,jaw in self.plan]
            self.seed=q[self.ids].copy()
            self.radius=float(v["radius"])
            self.table_front=v["table_front"]
            self.observed=1
            print(json.dumps(dict(hand=side,bottle=xy.tolist(),blue_frame=dest.tolist(),radius=self.radius,
                                  support=table,grasp_z=height,depth_samples=v["fit_points"])),file=sys.stderr,flush=True)
        name,target,jaw=self.plan[self.phase]
        if name in ("raise","align","insert") and self.ticks and self.ticks%4==0:
            try:
                v=locate(decoded(o["rgb_jpeg"]),decoded(o["depth_registered_mm_png"])*.001,o["K_rgb"],o["rgb_optical_to_base"])
                shift=v["bottle"]-self.source_xy
                if np.linalg.norm(shift)<.025:
                    self.observed+=1
                    for stage,goal,_ in self.plan:
                        if stage in ("align","insert","close","lift"):
                            goal[:2]+=shift*.4
                    self.source_xy+=shift*.4
            except ValueError:
                pass  # The approaching hand can hide the previously measured bottle.
        qa=q[self.ids]
        pose,_=self.arm.pose(qa)
        gap=np.linalg.norm(pose[:3,3]-target)
        above_and_clear=(name=="raise" and pose[2,3]>=target[2]-.012 and
                         pose[0,3]<self.table_front-.035)
        if self.ticks and (above_and_clear or gap<(.009 if name in ("insert","close","lower","release") else .018)):
            settled=self.ticks>=8 if name in ("close","release") else True
            if settled:
                if name=="close" and q[self.jaw] < self.radius-.009:
                    print("closure reached empty-jaw travel",file=sys.stderr,flush=True)
                    return {"finish":True}
                if name=="close":
                    self.held_rotation=pose[:3,:3].copy()
                elif name=="release":
                    self.held_rotation=None
                self.phase+=1; self.ticks=0
                if self.phase==len(self.plan):return {"finish":True}
                name,target,jaw=self.plan[self.phase]
        if self.ticks>65:
            print(f"phase {name} unreachable, TCP gap {gap}",file=sys.stderr,flush=True)
            return {"finish":True}
        self.ticks+=1
        if self.ticks==1 or self.ticks%20==0:
            print(f"tick={o['tick']} phase={name} gap={gap:.4f} measured_jaw={q[self.jaw]:.4f}",file=sys.stderr,flush=True)
        distance=np.linalg.norm(target-pose[:3,3])
        step=.014 if name in ("lift","draw","transfer","over_frame","lower") else .035
        intermediate=pose[:3,3]+(target-pose[:3,3])*min(1.,step/max(distance,.0001))
        if name in ("lift","draw","transfer","over_frame","lower") and q[self.jaw]<.012:
            print("lost cylinder: encoder reached empty closure",file=sys.stderr,flush=True)
            return {"finish":True}
        orientation=self.held_rotation
        phase_axis=self.axis
        if name=="withdraw":
            orientation=self.reset_rotation
        if name=="raise":
            phase_axis=np.r_[.72*self.axis[:2],-.69]
            intermediate=target
        self.seed=solve(self.arm,qa,intermediate,phase_axis,limits[self.ids],self.seed,
                        .015 if name=="raise" else .065, name not in ("withdraw","raise"), orientation)
        speed=.018 if name in ("insert","lower","close","release") else .035
        rows=[]
        for k in range(1,5):
            cmd=np.clip(q,limits[:,0],limits[:,1])
            delta=self.seed-qa
            advance=delta*min(1.,speed*k/max(.0001,np.max(np.abs(delta))))
            cmd[self.ids]=np.clip(qa+advance,limits[self.ids,0],limits[self.ids,1])
            cmd[self.jaw]=np.clip(q[self.jaw]+np.clip(jaw-q[self.jaw],-.002*k,.002*k),*limits[self.jaw])
            if self.held_rotation is not None and name!="release":
                cmd[self.jaw]=jaw
            rows.append(cmd.tolist())
        return {"joint_trajectory":rows}


if __name__=="__main__":
    policy=Policy()
    for line in sys.stdin:
        try:
            answer=policy.act(json.loads(line))
        except (ValueError,KeyError) as e:
            print(str(e),file=sys.stderr,flush=True)
            answer={"finish":True}
        print(json.dumps(answer,allow_nan=False),flush=True)
