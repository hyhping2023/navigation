"""Offline U3 closing contact-site screen from a measured public camera calibration."""

import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks.reach import CAD_X, CAD_Y, TCP_RADIUS, blocked


def dock_matrix(x, y, yaw):
    a = math.radians(yaw)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0, 0], [-s, c, 0, 0], [0, 0, 1, 0], [x, y, 0, 1]])


def screen(run, survey):
    cal = json.loads((run / "calibration.json").read_text())
    manifest = json.loads((run / "private/manifest.json").read_text())
    receipt = json.loads((run / "receipt.json").read_text())
    dock = manifest["dock"]
    f = manifest["frame"]
    world = np.eye(4)
    world[:3, :3] = np.array([f["ex"], f["ey"], [0.0, 0.0, 1.0]])
    world[3, :3] = f["origin_world_m"]
    original = (*dock["position_m"][:2], dock["yaw_deg"])
    camera_to_local = (
        np.array(cal["usd_camera_to_world_row"]["RGB"])
        @ np.linalg.inv(world)
        @ np.linalg.inv(dock_matrix(*original))
    )
    k = cal["K_fx_fy_cx_cy"]["RGB"]
    width, height = cal["resolution_wh"]["RGB"]
    pivot = np.array(survey["hinge_point"])
    angle = receipt["settled_door_deg"]
    front_at_zero = 0.946
    # Choose a fixed contact point on the manufacturer's exposed panel; order
    # follows the moving rigid door throughout closure.
    grid = np.array(
        [
            [x, front_at_zero, z]
            for x in np.arange(1.42, 1.832, 0.014)
            for z in np.arange(0.905, 1.323, 0.018)
        ]
    )
    angles = np.linspace(angle, 5.0, 12)
    path = []
    for theta in angles:
        a = math.radians(theta)
        c, s = math.cos(a), math.sin(a)
        path.append((grid - pivot) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + pivot)
    path = np.array(path)

    def test(pose):
        x, y, yaw = pose
        q = np.concatenate((path, np.ones((*path.shape[:-1], 1))), axis=2) @ np.linalg.inv(
            camera_to_local @ dock_matrix(*pose)
        )
        u = k[2] + k[0] * q[:, :, 0] / -q[:, :, 2]
        v = k[3] + k[1] * q[:, :, 1] / q[:, :, 2]
        in_view = (q[:, :, 2] < -0.03) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        ar = math.radians(yaw)
        distances = np.min(
            [
                np.linalg.norm(
                    path - np.array([x - math.sin(ar) * d, y + math.cos(ar) * d, 0.95038759]), axis=2
                )
                for d in (-0.031, 0.031)
            ],
            axis=0,
        )
        compatible = in_view & (distances <= TCP_RADIUS)
        return {
            "dock": list(pose),
            "visible_start_points": int(np.sum(in_view[0])),
            "reachable_visible_start_points": int(np.sum(compatible[0])),
            "sites_visible_in_range_at_all_12_angles": int(np.sum(compatible.all(axis=0))),
        }

    original_result = test(original)
    scanned = clear = 0
    initial = []
    best = []
    n = 0
    for xi in range(26):
        x = 1.10 + 0.05 * xi
        for yi in range(5):
            for yaw in (-110, -100, -90, -80, -70):
                a = math.radians(yaw)
                front = -min(dx * math.sin(a) + dy * math.cos(a) for dx in CAD_X for dy in CAD_Y)
                y = 1.0995 + 0.05 + 0.05 * yi + front
                scanned += 1
                if blocked(x, y, yaw):
                    continue
                clear += 1
                candidate = test((x, y, yaw))
                if candidate["reachable_visible_start_points"] > 0:
                    initial.append(candidate)
                if candidate["sites_visible_in_range_at_all_12_angles"] > 0:
                    n += 1
                    best.append(candidate)
    best.sort(key=lambda p: -p["sites_visible_in_range_at_all_12_angles"])
    return dict(
        source=str(run.name),
        points_per_angle=len(grid),
        angles_deg=angles.tolist(),
        observed_camera_to_dock_row=camera_to_local.tolist(),
        current=original_result,
        scanned=scanned,
        clear_nominal_hull=clear,
        candidates_with_any_visible_in_range_start_point=len(initial),
        nominal_start_candidates=initial,
        candidates_with_a_persistent_visible_point_inside_tcp_sphere=n,
        best_candidates=best[:3],
        scope="CAD panel samples plus measured camera extrinsics, conservative base obstacles and loose shoulder-to-TCP upper bound. No arm IK, dynamics, self-occlusion, instance segmentation or success demonstration.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--survey", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(screen(a.run, json.loads(a.survey.read_text())), indent=2) + "\n")
