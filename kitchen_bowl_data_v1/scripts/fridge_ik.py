"""SDK FK and constrained IK for the measured handle arc; dimensions and poses in metres."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "robot/l1_sdk_resolved.urdf"
HINGE = np.array([-.166,.184,.210])
GRIP = np.array([.117,.260,.215])
LAYOUT = json.loads((ROOT/"layout.json").read_text())
ORIGIN = np.array(next(row[3] for row in LAYOUT["instances"] if row[0]=="Fridge"))
MOUNT = .25238759219331547
PAD_OFFSET = .009
DOCK = np.array(LAYOUT["robot_dock"]["xy"]) - ORIGIN[:2]
YAW = LAYOUT["robot_dock"]["yaw_deg"]
SIDE = "right"


def matrix(p, rot=None):
    m=np.eye(4)
    m[:3,3]=p
    if rot is not None:
        m[:3,:3]=rot
    return m


def zm(deg):
    return Rotation.from_euler("z", deg, degrees=True).as_matrix()


class SDKArm:
    def __init__(self, side):
        self.side=side
        urdf=ET.parse(SDK)
        joints={j.find("child").get("link"):j for j in urdf.findall("joint")}
        child=f"xarm_{side}_hand_tcp"
        stack=[]
        while child!="xarm_body_link0":
            j=joints[child]
            xyz=np.fromstring(j.find("origin").get("xyz"), sep=" ")
            rpy=np.fromstring(j.find("origin").get("rpy"), sep=" ")
            a=j.find("axis")
            lim=j.find("limit")
            stack.append((matrix(xyz,Rotation.from_euler("xyz",rpy).as_matrix()),
                          None if a is None else np.fromstring(a.get("xyz"),sep=" "),
                          None if lim is None else (float(lim.get("lower")),float(lim.get("upper")))))
            child=j.find("parent").get("link")
        self.chain=stack[::-1]
        self.bounds=np.array([item[2] for item in self.chain if item[1] is not None]).T
        home=json.loads((SDK.parent/"home.json").read_text())
        self.home=np.array([home[f"xarm_{side}_joint{i}"] for i in range(1,8)])

    def pose(self,q):
        T=matrix([0,0,MOUNT]); links=[]; k=0
        for m,a,_ in self.chain:
            T=T@m
            if a is not None:
                T[:3,:3]=T[:3,:3]@Rotation.from_rotvec(a*q[k]).as_matrix()
                k+=1; links.append(T[:3,3].copy())
        return T,np.array(links)


def grip_world(angle):
    return ORIGIN+HINGE+zm(angle)@(GRIP-HINGE)


def target(angle,dock,yaw,side,approach=0):
    # Keep the jaw line horizontal. On the open door gradually yaw the hand
    # with the surface to retain clearance between the finger backs and door.
    d=zm(.56*angle)@np.array([0.,-1.,0.])
    hand_y=np.array([-d[1],d[0],0.])
    if side=="right":
        hand_y=-hand_y
    orient=np.column_stack((np.cross(hand_y,d),hand_y,d))
    tcp=grip_world(angle)-d*(PAD_OFFSET+approach)
    return zm(-yaw)@(tcp-np.r_[ORIGIN[:2]+dock,0.]), zm(-yaw)@orient


def solution(arm, angles, dock, yaw, side):
    sol=[]; q=arm.home
    for angle,approach in angles:
        goal,R=target(angle,dock,yaw,side,approach)
        def residual(x):
            m,links=arm.pose(x)
            outward=links[2,1]*(1 if arm.side=="left" else -1)
            return np.r_[m[:3,3]-goal,.12*Rotation.from_matrix(R.T@m[:3,:3]).as_rotvec(),2.0*min(0.,outward-.146),.0003*(x-q)]
        starts=[q]
        if len(sol)==0:
            rng=np.random.default_rng(142)
            starts += [rng.uniform(*arm.bounds) for _ in range(16)]
        best=None
        for seed in starts:
            fit=least_squares(residual,seed,bounds=arm.bounds,max_nfev=90)
            if best is None or fit.cost<best.cost:
                best=fit
            if np.linalg.norm(fit.fun[:3])<.0015 and np.linalg.norm(fit.fun[3:6])<.003:break
        q=best.x
        m,_=arm.pose(q)
        sol.append(dict(angle_deg=angle,approach_m=approach,q_rad=q.tolist(),tcp_in_base_m=m[:3,3].tolist(),
                        position_error_m=float(np.linalg.norm(m[:3,3]-goal)),rotation_error_deg=float(
                            np.rad2deg(Rotation.from_matrix(R.T@m[:3,:3]).magnitude()))))
    return sol


def plan(dock=DOCK,yaw=YAW,side=SIDE,end=80,step=1):
    angles=[(0,.065),(0,.030),(0,0.)]+[(i,0.) for i in range(step,end+1,step)]
    sol=solution(SDKArm(side),angles,dock,yaw,side)
    return dict(side=side, fridge_origin_m=ORIGIN.tolist(),dock_xy_layout_m=(ORIGIN[:2]+dock).tolist(),
                dock_offset_m=dock.tolist(),yaw_deg=yaw,waypoints=sol,
                max_position_error_m=max(s["position_error_m"] for s in sol),
                max_orientation_error_deg=max(s["rotation_error_deg"] for s in sol))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dx",type=float,default=DOCK[0]);p.add_argument("--dy",type=float,default=DOCK[1])
    p.add_argument("--yaw",type=float,default=YAW);p.add_argument("--side",default=SIDE)
    p.add_argument("--out",type=Path,default=ROOT/"validation/fridge_ik.json")
    args=p.parse_args()
    result=plan(np.array([args.dx,args.dy]),args.yaw,args.side)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(result["max_position_error_m"],result["max_orientation_error_deg"])
