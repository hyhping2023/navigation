"""Known-geometry mechanical qualification. A 48 mm cylinder starts on a pedestal."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from qualify import DT, HERE, fk, transform

POINT = np.asarray([.28, -.30, .59])
HEIGHT = .08
PAYLOAD = "/World/Metrology/Cylinder"
SUPPORT = "/World/Metrology/Pedestal"


def create_fixture(stage, root, side, offset_x=0.):
    from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
    world = transform([.3,-.2,0], Rotation.from_euler("z",30,degrees=True))
    point = POINT * [1, 1 if side=="right" else -1, 1]
    position = (world @ [*(point + [offset_x,0,0]),1])[:3]
    bottle = UsdGeom.Cylinder.Define(stage, PAYLOAD)
    bottle.CreateRadiusAttr(.024)
    bottle.CreateHeightAttr(HEIGHT)
    bottle.AddTranslateOp().Set(Gf.Vec3d(*position))
    UsdPhysics.CollisionAPI.Apply(bottle.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(bottle.GetPrim())
    UsdPhysics.MassAPI.Apply(bottle.GetPrim()).CreateMassAttr(.12)
    PhysxSchema.PhysxRigidBodyAPI.Apply(bottle.GetPrim()).CreateSleepThresholdAttr(0.)
    PhysxSchema.PhysxContactReportAPI.Apply(bottle.GetPrim()).CreateThresholdAttr(0)
    table = UsdGeom.Cube.Define(stage,SUPPORT)
    table.CreateSizeAttr(1)
    table.AddTranslateOp().Set((position[0],position[1],position[2]-HEIGHT/2-.015))
    table.AddScaleOp().Set((.12,.12,.03))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    meta = json.loads((HERE/"asset.json").read_text())
    fingers = [root + meta["rigid_links"][f"xarm_{side}_{x}_finger"].removeprefix("/L1")
               for x in ["right","left"]]
    return dict(fingers=fingers, center=position.tolist(), side=side, point=point.tolist(), cylinder_offset_x_m=offset_x)


def solve_positions(side, point):
    urdf = ET.parse(HERE/"l1_sdk_resolved.urdf").getroot()
    q = {j.get("name"):0. for j in urdf.findall("joint")}
    joints = [f"xarm_{side}_joint{i}" for i in range(1,8)]
    bounds = [[float(urdf.find(f'joint[@name="{n}"]/limit').get(k)) for n in joints] for k in ["lower","upper"]]
    reference = np.array([.65,.93,-.96,1.17,1.22,-.14,-1.21])
    if side=="left":
        reference *= [-1,-1,-1,1,-1,-1,-1]
    poses = []
    for z in [0.,.06]:
        def residual(x):
            q.update(zip(joints,x))
            tcp = fk(urdf,q,transform([0,0,.252387592193]))[f"xarm_{side}_hand_tcp"]
            rotation = Rotation.from_matrix(np.diag([1,-1,-1]) @ tcp[:3,:3]).as_rotvec()
            return np.r_[tcp[:3,3] - point - [0,0,z], .3*rotation, .004*(x-reference)]
        sol = least_squares(residual, reference, bounds=bounds, max_nfev=300)
        if np.linalg.norm(sol.fun[:3]) > .001:
            raise ValueError(sol.fun)
        reference = sol.x
        poses.append(reference)
    return joints, poses


def run_fixture(setup, art, sim, links, names, tick, target, out):
    side = setup["side"]
    joint_names, (grasp, lifted) = solve_positions(side,setup["point"])
    ids = [names.index(n) for n in joint_names]
    active, follower = [names.index(f"xarm_{side}_finger_joint{i}") for i in [1,2]]
    contact = sim.create_rigid_contact_view(PAYLOAD, [*setup["fingers"],SUPPORT], max_contact_data_count=128)
    payload = sim.create_rigid_body_view(PAYLOAD)
    assert payload.count == 1 and contact.sensor_count == 1 and contact.filter_count == 3
    initial = target.copy()
    initial[0,ids] = grasp
    initial[0,[active,follower]] = .042
    # Position initialization is confined to the engineering fixture reset. No payload repositioning.
    art.set_dof_positions(initial, np.asarray([0],np.uint32))
    art.set_dof_velocities(np.zeros_like(initial), np.asarray([0],np.uint32))
    target[:] = initial
    target[0,follower] = 0
    rows = []
    pad_ids = [links.index(f"xarm_{side}_{x}_finger") for x in ["right","left"]]
    def observe(phase):
        force = np.linalg.norm(contact.get_normal_contact_force_matrix(dt=DT).reshape(3,3),axis=1)
        body = payload.get_transforms()[0,:3].copy()
        q = art.get_dof_positions()[0]
        pad = art.get_link_transforms()[0,pad_ids,:3].mean(axis=0)
        points_local = {}
        if phase == "hold":
            _, points, _, _, counts, starts = contact.get_contact_data(DT)
            for j, idx in enumerate(pad_ids):
                start = int(starts[0,j])
                count = int(counts[0,j])
                pose = art.get_link_transforms()[0,idx]
                local = Rotation.from_quat(pose[3:]).inv().apply(points[start:start+count] - pose[:3])
                points_local[links[idx]] = local.tolist()
        rows.append(dict(phase=phase,xyz=body.tolist(), contact_points_finger_frame=points_local,right_finger_N=float(force[0]),
                         left_finger_N=float(force[1]),support_N=float(force[2]),
                         jaw_m=[float(q[active]),float(q[follower])], object_to_jaw_midpoint_m=(body-pad).tolist()))
    def step(phase,count):
        for _ in range(count):
            tick()
            observe(phase)
    step("open",30)
    for k in range(40):
        target[0,active] = .042 + (k+1)/40*(.009-.042)
        step("close",1)
    step("closed",25)
    for phase, start, stop in [("lift",grasp,lifted),("hold",lifted,lifted),
                               ("lower",lifted,grasp)]:
        for k in range(60):
            target[0,ids] = start + (stop-start)*(k+1)/60
            step(phase,1)
    target[0,active] = .042
    step("release",60)
    hold = [r for r in rows if r["phase"]=="hold"]
    release = rows[-20:]
    h0 = np.mean([r["xyz"][2] for r in rows[10:30]])
    slip = np.asarray([r["object_to_jaw_midpoint_m"] for r in hold])
    checks = dict(lift=bool(min(r["xyz"][2] for r in hold) - h0 > .04),
                  unsupported_bilateral_hold=all(r["left_finger_N"]>.03 and r["right_finger_N"]>.03 and r["support_N"]<.01 for r in hold),
                  slip=bool(np.linalg.norm(slip-slip[0],axis=1).max()<.003),
                  release=all(r["support_N"]>.2 and r["left_finger_N"]<.01 and r["right_finger_N"]<.01 and abs(r["xyz"][2]-h0)<.004 for r in release))
    out.update(fixture="known geometry 48mm cylinder, 120g, fixed 120mm pedestal", reset=setup,
               contact_filter_order=[*setup["fingers"],SUPPORT], trace=rows, checks=checks)
    if not all(checks.values()):
        raise ValueError(checks)


def create_backstops(stage):
    """Four stationary 7 mm probes touch the backs of opening fingers."""
    from pxr import Gf, UsdGeom, UsdPhysics
    locations = []
    urdf = ET.parse(HERE/"l1_sdk_resolved.urdf").getroot()
    state = {j.get("name"): 0. for j in urdf.findall("joint")}
    base = transform([.3,-.2,0],Rotation.from_euler("z",30,degrees=True)) @ transform([0,0,.252387592193])
    for side in ("right","left"):
        point = POINT * [1, 1 if side=="right" else -1, 1]
        names, (grasp, _) = solve_positions(side,point)
        state.update(zip(names,grasp))
        for num in (1,2):
            state[f"xarm_{side}_finger_joint{num}"] = .035
        poses = fk(urdf,state,base)
        for label, sign in [("right",-1),("left",1)]:
            finger = f"xarm_{side}_{label}_finger"
            path = "/World/Metrology/" + finger + "_backstop"
            center = (poses[finger] @ [0,.026*sign,.025,1])[:3]
            sphere = UsdGeom.Sphere.Define(stage,path)
            sphere.CreateRadiusAttr(.007)
            sphere.AddTranslateOp().Set(Gf.Vec3d(*center))
            UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
            locations.append(dict(finger=finger, sphere=path, center=center.tolist()))
    return locations


def run_backstops(setup, art, sim, links, names, tick, target, out):
    meta = json.loads((HERE/"asset.json").read_text())
    views = {}
    hits = {}
    for item in setup:
        name = item["finger"]
        actor = "/World" + meta["rigid_links"][name]
        views[name] = sim.create_rigid_contact_view(actor,[item["sphere"]],max_contact_data_count=32)
        hits[name] = []
    for k in range(90):
        for side in ["right","left"]:
            target[0,names.index(f"xarm_{side}_finger_joint1")] = .012 + min(1,(k+1)/60)*.031
        tick()
        poses = art.get_link_transforms()[0]
        for name, view in views.items():
            forces, points, normals, _, counts, starts = view.get_contact_data(DT)
            pose = poses[links.index(name)]
            rot = Rotation.from_quat(pose[3:]).inv()
            for idx in range(int(starts[0,0]), int(starts[0,0]+counts[0,0])):
                if abs(float(forces[idx,0])) < .05:
                    continue
                local = rot.apply(points[idx] - pose[:3])
                hits[name].append(dict(tick=k, point_local_m=local.tolist(), normal_local=rot.apply(normals[idx]).tolist(),
                                       normal_force_N=float(forces[idx,0])))
    out.update(metrology="fixed 7mm-radius spheres contacting proximal outer finger surfaces during opening",
               spheres=setup, hits=hits)
    checks = {n: len(rows)>0 and all(r["point_local_m"][2]<.05 for r in rows) for n,rows in hits.items()}
    out["checks"] = checks
    if not all(checks.values()):
        raise ValueError(checks)
