"""Check SDK reach, jaw travel and finger clearance in the authored seasoning station.

Run from the benchmark root with NumPy/SciPy:
    python scripts/verify_seasoning_reach.py --output validation/seasoning_reach.json
"""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from fridge_ik import ROOT, SDKArm, zm


# Each seed selects an elbow posture. Targets come from the authored layout
# and all final joints are solved against the SDK URDF, inside its joint limits.
# Tuple: arm, dock XY, wrist tilt/azimuth/jaw yaw (deg), open gap, contact gap, seed.
TARGETS = {
    "SaltShaker": ("left", (1.58, 2.14), (22, 0, 270), .054, .048,
                   (-1.6497, -.1686, 1.5707, .6783, 1.5706, -.5097, -1.2656)),
    "SugarLid": ("right", (1.58, 2.14), (22, 0, 270), .024, .016,
                 (1.7204, .0419, -1.5707, .5480, -1.5707, .5061, 1.3365)),
    "SugarCube1": ("right", (1.56, 2.14), (12, 30, 90), .029, .023,
                   (1.5455, -.1438, -1.1076, .2165, 1.1940, -.3331, -1.4294)),
    "SugarCube2": ("right", (1.56, 2.14), (24, 0, 270), .029, .023,
                   (1.5655, .1372, -1.5707, .6691, -1.5706, .5319, 1.1465)),
    "SugarCube3": ("left", (1.55, 2.26), (12, -75, 270), .029, .023,
                   (-1.5340, -.1356, 1.3711, .6260, 1.5660, -.4804, -1.5054)),
}
CUBES = tuple(name for name in TARGETS if name.startswith("SugarCube"))
SOURCES = ("assets/seasonings.usda", "layout.json", "robot/l1_sdk_resolved.urdf",
           "robot/l1_bimanual.usda", "robot/pad_calibration.json", "scripts/fridge_ik.py")


def mesh_points(layer, name):
    match = re.search(r'def Mesh "' + re.escape(name) + r'".*?point3f\[\] points = (\[[^\n]+\])',
                      layer, re.S)
    if not match:
        raise ValueError("Missing mesh " + name)
    return np.asarray(ast.literal_eval(match[1]))


class Finger:
    def __init__(self, side, digit, layer, calibration):
        name = f"xarm_{side}_{digit}_finger"
        points = mesh_points(layer.split(f'over "{name}"', 1)[1], "Pad")
        center = np.array(calibration[name]["center"])
        self.points = points - center
        self.sign = 1 if digit == "left" else -1
        # Finger origins start at ±6 mm per the SDK finger joints. The measured
        # inward face is 7.7 mm from that origin. Each face travels with one joint.
        self.jaw_offset = abs(center[1]) - .006
        faces = ConvexHull(points).simplices
        self.edges = np.concatenate((faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]))

    def vertices(self, width, rotation, center):
        offset = [0, self.sign*width/2, 0]
        return (self.points + offset) @ rotation.T + center

    def below(self, points, height):
        # Clip the actual convex finger hull at the rim or adjacent cube top.
        # Edge intersections include the extremal vertices of the planar cut.
        a, b = points[self.edges[:,0]], points[self.edges[:,1]]
        cross = (a[:,2]-height)*(b[:,2]-height) < 0
        a, b = a[cross], b[cross]
        t = (height-a[:,2])/(b[:,2]-a[:,2])
        return np.concatenate((points[points[:,2] <= height], a+t[:, None]*(b-a)))


def horizontal_gap(points, rectangle):
    a = points[ConvexHull(points[:, :2]).vertices, :2]
    edges = np.roll(a, -1, axis=0)-a
    normals = np.column_stack((-edges[:,1], edges[:,0]))
    normals /= np.linalg.norm(normals, axis=1)[:,None]
    axes = np.vstack((normals, np.eye(2)))
    u, v = axes @ a.T, axes @ rectangle.T
    return max((v.min(1)-u.max(1)).max(), (u.min(1)-v.max(1)).max())


class Station:
    def __init__(self):
        layout = json.loads((ROOT / "layout.json").read_text())
        self.xyz = {n: np.array(xyz) for n, _, _, xyz, _ in layout["instances"]}
        if any(yaw for n, _, _, _, yaw in layout["instances"] if n in CUBES):
            raise ValueError("Update the neighbouring cube boxes for rotated cube mounts")
        layer = (ROOT / "assets/seasonings.usda").read_text()
        self.tray_rim = self.xyz["SeasoningTray"][2] + mesh_points(layer, "EastWall")[:,2].max()
        self.seat_top = self.xyz["SugarLid"][2] + mesh_points(layer, "Seat")[:,2].max()
        self.jar = self.xyz["SugarJar"]
        self.floor = self.jar[2] + mesh_points(layer, "Floor")[:,2].max()
        arc = mesh_points(layer, "Wall00")
        self.rim = self.jar[2] + arc[:,2].max()
        # The two inner vertices of the first annular wedge set the safe inradius.
        xy = np.unique(arc[:,:2], axis=0)
        inner = xy[np.argsort(np.linalg.norm(xy, axis=1))[:2]]
        self.inradius = np.linalg.norm(inner.mean(0))
        crystal = mesh_points(layer, "Crystal")
        lo, hi = crystal.min(0), crystal.max(0)
        self.box = np.array([(lo[0],lo[1]), (hi[0],lo[1]), (hi[0],hi[1]), (lo[0],hi[1])])
        self.crystal_top = hi[2]
        self.pad_layer = (ROOT / "robot/l1_bimanual.usda").read_text()
        self.calibration = json.loads((ROOT / "robot/pad_calibration.json").read_text())["values"]["pad_patches"]

    def clearance(self, finger, points, name, dz):
        if name == "SaltShaker":
            return {"above_tray_rim": points[:,2].min()-self.tray_rim}
        if name == "SugarLid":
            return {"above_lid_disk": points[:,2].min()-(self.seat_top+dz)}
        values = {"jar_floor": points[:,2].min()-self.floor}
        lower = finger.below(points, self.rim)
        if len(lower):
            values["jar_wall"] = self.inradius - np.linalg.norm(lower[:,:2]-self.jar[:2], axis=1).max()
        for other in CUBES:
            if name == other:
                continue
            other_center = self.xyz[other]
            lower = finger.below(points, other_center[2]+self.crystal_top)
            if len(lower):
                values["clear_of_"+other] = horizontal_gap(lower, self.box + other_center[:2])
        return values


def assess(name, spec, station):
    side, dock, angles, opening, contact_width, seed = spec
    arm = SDKArm(side)
    tilt, az, yaw = np.deg2rad(angles)
    lean = Rotation.from_rotvec(tilt*np.array([-np.sin(az), np.cos(az), 0])).as_matrix()
    down = lean @ [0,0,-1]
    jaw = lean @ [np.cos(yaw), np.sin(yaw), 0]
    target_rotation = np.column_stack((np.cross(jaw, down), jaw, down))
    base_rotation = zm(180)
    origin = np.r_[dock, 0]
    fingers = [Finger(side, d, station.pad_layer, station.calibration) for d in ("left", "right")]
    pad_origin = station.xyz[name].copy()
    pad_origin[2] += .051 if name=="SaltShaker" else .030 if name=="SugarLid" else .003
    q = np.clip(seed, *arm.bounds)
    rows, clearance = [], {}
    for rise in np.linspace(0, .070, 15):
        delta = -rise*down if name not in CUBES else np.array([0.,0.,rise])
        if name == "SugarCube3":
            delta[0] = .65*max(0, rise-.014)
        target = base_rotation.T @ (pad_origin+delta-.009*down-origin)
        def residual(joints):
            pose, links = arm.pose(joints)
            rotation_error = (base_rotation.T@target_rotation).T @ pose[:3,:3]
            outward = (1 if side=="left" else -1)*links[2,1]
            return np.r_[pose[:3,3]-target, .14*Rotation.from_matrix(rotation_error).as_rotvec(),
                         max(0., .13-outward)]
        solution = least_squares(residual, q, bounds=arm.bounds, max_nfev=120, gtol=1e-12)
        q = solution.x
        pose, _ = arm.pose(q)
        rotation = base_rotation @ pose[:3,:3]
        center = origin + base_rotation @ pose[:3,3] + .009*rotation[:,2]
        rows.append(dict(lift_m=rise, pad_xyz_m=center.tolist(), q_rad=q.tolist(),
                         error_m=np.linalg.norm(center-pad_origin-delta),
                         error_deg=np.rad2deg(Rotation.from_matrix(target_rotation.T@rotation).magnitude())))
        for finger in fingers:
            for gap in (opening, contact_width):
                points = finger.vertices(gap, rotation, center)
                for k, v in station.clearance(finger, points, name, delta[2]).items():
                    clearance[k] = min(clearance.get(k, np.inf), v)
    cmd = [gap/2+fingers[0].jaw_offset for gap in (opening, contact_width)]
    x_clear = dock[0] - .2775 - 1.26  # SDK CAD forward extent; TableB's near worktop edge.
    checks = dict(arm_reach=all(r["error_m"]<.002 and r["error_deg"]<1.5 for r in rows),
                  finger_clearance=all(v>.001 for v in clearance.values()),
                  jaw_travel=all(0<=q<=.044 for q in cmd), chassis_outside_worktop=x_clear>.01)
    return dict(arm=side, dock_xy_m=dock, dock_yaw_deg=180, chassis_front_to_edge_m=x_clear,
                pad_target_layout_m=pad_origin.tolist(), jaw_axis_layout=jaw.tolist(),
                approach_axis_layout=down.tolist(), approach_gap_and_grasp_width_m=[opening,contact_width],
                jaw_open_and_contact_joint_m=cmd, min_finger_clearance_m=clearance, poses=rows,
                checks={k:bool(v) for k,v in checks.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"validation/seasoning_reach.json")
    args = parser.parse_args()
    station = Station()
    cases = {name:assess(name, spec, station) for name,spec in TARGETS.items()}
    report = dict(passed=all(all(v["checks"].values()) for v in cases.values()),
                  method="SDK URDF FK/IK and calibrated convex finger hulls at 5 mm lift intervals; "
                         "layout poses, jaw widths, worktop edge and adjacent crystal projections in metres. "
                         "This geometric access check does not execute an L1 grasp or test whole-arm contacts.",
                  command="python scripts/verify_seasoning_reach.py --output validation/seasoning_reach.json",
                  sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES},
                  targets=cases)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for n,c in cases.items():
        print(n, c["checks"], c["min_finger_clearance_m"])
    if not report["passed"]:
        raise SystemExit(1)
