"""Check a right-arm approach and vertical lift at the water bowl's north rim."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from fridge_ik import PAD_OFFSET, ROOT, SDKArm, zm
from verify_seasoning_reach import Finger, TARGETS, mesh_points


def project_clearance(a, b, axes):
    """Each separating projection gives a conservative clearance in metres."""
    pa, pb = a @ axes.T, b @ axes.T
    return max((pa.min(0)-pb.max(0)).max(), (pb.min(0)-pa.max(0)).max())


def hull_axes(points):
    hull = ConvexHull(points)
    triangles = hull.simplices
    edges = points[triangles[:,[1,2,0]]] - points[triangles]
    edges = edges.reshape(-1,3)
    edges /= np.linalg.norm(edges,axis=1)[:,None]
    return hull.equations[:,:3], np.unique(np.round(edges,7),axis=0)


def verify():
    layout = json.loads((ROOT/"layout.json").read_text())
    _, _, _, origin, yaw = next(r for r in layout["instances"] if r[0]=="WaterBowl")
    if yaw != 0:
        raise ValueError("Rim axes require the shared zero-yaw layout placement")
    layer = (ROOT/"assets/water_bowl.usda").read_text()
    origin = np.asarray(origin)
    grip = mesh_points(layer, "RimGripNorth")
    # The outer pad bears on the flat land and the inner pad on the adjoining
    # circular lip. Shift 0.4 mm inward and pinch at the top of the bead.
    pad_target = origin + (grip.min(0)+grip.max(0))/2 + [0.,-.0004,.005]
    width = float(np.ptp(grip[:,1])) + .0008
    parts = ["Foot","RimGripSouth","RimGripNorth"]
    parts += [f"{prefix}Wall{i:02}" for prefix in ("Rim","Side") for i in range(32)]
    colliders = {}
    for name in parts:
        points = mesh_points(layer,name)
        colliders[name] = (points,*hull_axes(points))
    grasp_zone = {"RimGripNorth","RimWall07","RimWall08"}
    calibrated = json.loads((ROOT/"robot/pad_calibration.json").read_text())["values"]["pad_patches"]
    pad_layer = (ROOT/"robot/l1_bimanual.usda").read_text()
    fingers = [Finger("right", digit, pad_layer, calibrated) for digit in ("left","right")]
    arm = SDKArm("right")
    dock = np.array([1.60,1.879,0.])
    base = zm(180)
    down = Rotation.from_euler("y",22,degrees=True).apply([0.,0.,-1.])
    jaw = np.array([0.,-1.,0.])
    nominal = np.column_stack((np.cross(jaw,down), jaw, down))
    # The published nearby right-arm lid posture selects the elbow branch.
    q = np.asarray(TARGETS["SugarLid"][-1])
    opening = .044
    clearances = {}
    contact_errors = {"inner":[],"outer":[]}
    waypoints = []
    for phase, offsets in (("approach",np.linspace(.070,0,15)), ("close",np.linspace(opening,width,8)),
                           ("lift",np.linspace(0,.075,16))):
        for offset in offsets:
            bowl_shift = np.array([0.,0.,offset if phase=="lift" else 0.])
            target = pad_target + (-offset*down if phase=="approach" else bowl_shift)
            tcp = base.T @ (target-PAD_OFFSET*down-dock)

            def residual(joints):
                pose, links = arm.pose(joints)
                error = (base.T@nominal).T @ pose[:3,:3]
                return np.r_[pose[:3,3]-tcp, .14*Rotation.from_matrix(error).as_rotvec(),
                             max(0.,.13+links[2,1])]

            q = least_squares(residual,q,bounds=arm.bounds,max_nfev=120,gtol=1e-12).x
            pose, _ = arm.pose(q)
            rotation = base @ pose[:3,:3]
            center = dock + base @ pose[:3,3] + PAD_OFFSET*rotation[:,2]
            gap = width if phase=="lift" else opening if phase=="approach" else offset
            for side,finger in zip(("inner","outer"),fingers):
                vertices = finger.vertices(gap,rotation,center)
                local = vertices - origin - bowl_shift
                f_normals,f_edges = hull_axes(local)
                distances = {"table":vertices[:,2].min()-layout["table_top"]}
                contact = []
                for name,(points,normals,edges) in colliders.items():
                    distance = project_clearance(local,points,np.vstack((f_normals,normals,np.eye(3))))
                    if distance < .001:
                        # Add the remaining separating axes for near-contact pairs.
                        axes = np.cross(f_edges[:,None,:],edges).reshape(-1,3)
                        lengths = np.linalg.norm(axes,axis=1)
                        axes = axes[lengths>1e-6] / lengths[lengths>1e-6,None]
                        distance = max(distance,project_clearance(local,points,axes))
                    if name in grasp_zone:
                        contact.append(distance)
                    else:
                        key = "adjacent_rim" if name.startswith("Rim") else "lower_bowl"
                        distances[key] = min(distances.get(key,np.inf), distance)
                for key, distance in distances.items():
                    clearances[key] = min(clearances.get(key, np.inf), distance)
                if phase=="lift":
                    contact_errors[side].append(abs(min(contact)))
            waypoints.append(dict(phase=phase,offset_m=float(offset),q_rad=q.tolist(),
                                  pad_error_m=float(np.linalg.norm(center-target)),
                                  rotation_error_deg=float(np.rad2deg(
                                      Rotation.from_matrix(nominal.T@rotation).magnitude()))))
    jaw_positions = [gap/2+fingers[0].jaw_offset for gap in (opening,width)]
    checks = dict(reach=all(w["pad_error_m"]<.002 and w["rotation_error_deg"]<1.5
                            for w in waypoints),
                  opposing_jaw_travel=all(0 <= pos <= .044 for pos in jaw_positions),
                  clear_table_and_adjacent_bowl=min(clearances.values())>.0005,
                  opposed_rim_faces=all(max(values)<.0005 for values in contact_errors.values()),
                  chassis_outside_table=dock[0]-.2775-1.26>.010)
    sources = ("assets/water_bowl.usda", "layout.json", "robot/l1_sdk_resolved.urdf",
               "robot/l1_bimanual.usda", "robot/pad_calibration.json",
               "scripts/fridge_ik.py", "scripts/verify_seasoning_reach.py", "scripts/verify_water_reach.py")
    return dict(passed=bool(all(checks.values())), checks={k:bool(v) for k,v in checks.items()},
                method="Constrained SDK URDF IK, calibrated convex finger hulls and bowl colliders. "
                       "Approach/lift sampled every 5 mm; eight jaw-closing samples. "
                       "Lift assumes held contact; this geometric calculation does not measure forces or slip.",
                arm="right",dock_xy_m=dock[:2].tolist(),dock_yaw_deg=180,
                pad_target_layout_m=pad_target.tolist(),approach_axis_layout=down.tolist(),
                jaw_axis_layout=jaw.tolist(),free_gap_and_contact_width_m=[opening,width],
                max_opposed_rim_separation_or_penetration_m={k:float(max(v)) for k,v in contact_errors.items()},
                jaw_open_and_contact_joint_m=jaw_positions,approach_m=.070,vertical_lift_m=.075,
                min_finger_clearance_m={k:float(v) for k,v in clearances.items()},
                waypoints=waypoints,sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                                            for p in sources})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"validation/bowl_water_reach.json")
    args = parser.parse_args()
    result = verify()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["checks"], result["min_finger_clearance_m"])
    raise SystemExit(0 if result["passed"] else 1)
