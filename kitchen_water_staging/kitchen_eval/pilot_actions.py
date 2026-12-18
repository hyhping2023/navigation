"""Stationary, joint-drive primitives for the fixed L1 kitchen pilot.

Construct once per episode. Waypoints are (120-Hz ticks, absolute joint targets).
Only measured robot joints and the command history are available during a rollout.
"""
from functools import lru_cache
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.fridge_ik import LAYOUT, PAD_OFFSET, ROOT, SDKArm, zm


STANDARD_ACTIONS = ("reach_handle", "grip", "pull", "reach_shelf", "lift", "release",
                    "retract", "wait", "close_door", "place_table", "place_shelf")
PREP_ACTIONS = ("reach_bowl", "grip", "lift", "place_table", "release", "retract", "wait")


def _orientation(jaw, direction):
    return np.column_stack((np.cross(jaw, direction), jaw, direction))


def _fit(arm, dock, pad, orientation, seed):
    """Fit the SDK pad centre and approach frame, with lateral elbow clearance."""
    base = zm(-dock["yaw_deg"])
    goal = base @ (np.asarray(pad) - np.r_[dock["xy"], 0])
    orient = base @ orientation
    def residual(q):
        m, links = arm.pose(q)
        center = m[:3, 3] + PAD_OFFSET * m[:3, 2]
        outward = links[2, 1] * (1 if arm.side == "left" else -1)
        return np.r_[center - goal, .09 * Rotation.from_matrix(orient.T @ m[:3, :3]).as_rotvec(),
                     1.5 * min(0., outward - .14), .00015 * (q - seed)]
    return least_squares(residual, seed, bounds=arm.bounds, max_nfev=160).x


@lru_cache(maxsize=2)
def _postures(prep):
    dock = LAYOUT["prep_dock" if prep else "robot_dock"]
    arm = SDKArm("left")
    if prep:
        # Same pad offset, jaw axis, 27° rim tilt and five approach/lift
        # offsets as scripts/verify_prep_access.py, using the authored layout.
        theta = np.deg2rad(27.)
        orient = _orientation([1., 0., 0.], [0., -np.sin(theta), -np.cos(theta)])
        origin = np.array(next(row[3] for row in LAYOUT["instances"] if row[0] == "BowlSmall"))
        rim = origin + [.065, 0., .067]
        path = [("approach", rim + [0., .03, .055]), ("near", rim + [0., .01, .025]),
                ("grasp", rim), ("rise", rim + [0., .008, .042]),
                ("clear", rim + [0., .047, .095]),
                ("over_table", [1.43, 1.035, .955]), ("table", [1.43, 1.035, .842])]
    else:
        # The best bounded extension toward the authored right tomato falls
        # short at the shelf mouth. Keep that real residual in the motion.
        orient = _orientation([1., 0., 0.], [0., -1., 0.])
        origin = np.array(next(row[3] for row in LAYOUT["instances"] if row[0] == "TomatoRight"))
        fruit = origin + [0., 0., .027]
        path = [("approach", fruit + [0., .24, .03]), ("near", fruit + [0., .14, 0.]),
                ("grasp", fruit), ("rise", fruit + [0., .11, .045]),
                ("clear", fruit + [0., .24, .065]), ("over_table", [2.164, 1.12, .92]),
                ("table", [2.164, 1.10, .795])]
    poses = {}
    seed = arm.home
    if prep:
        # A direct home-to-rim interpolation passes through the tabletop.
        # Lift on its aisle side before rotating the wrist into the rim-grasp
        # branch of the verified fixture (near +pi/2 on joints 3 and 5).
        home_orientation = zm(dock["yaw_deg"]) @ arm.pose(arm.home)[0][:3, :3]
        poses["edge_low"] = _fit(arm, dock, [1.83, 1.22, .69], home_orientation, seed)
        poses["edge_high"] = _fit(arm, dock, [1.75, 1.27, 1.], home_orientation, poses["edge_low"])
        seed = np.array([-1.86, -.16, 1.55, .63, 1.55, -.47, -1.39])
    for name, point in path:
        seed = _fit(arm, dock, point, orient, seed)
        poses[name] = seed
    if prep:
        poses["turn"] = _fit(arm, dock, [1.75, 1.27, .98], orient, poses["approach"])
        # Swing the wrist away from the left edge of the refrigerator before
        # extending the elbow toward the stack.
        poses["aisle"] = _fit(arm, dock, [1.54, 1.15, .95], orient, poses["approach"])
    return poses


class Skills:
    def __init__(self, dof_names, home, dock):
        self.names = list(dof_names)
        self.home = (np.asarray([home.get(n, .038) for n in self.names])
                     if isinstance(home, dict) else np.asarray(home, dtype=float))
        def matches(ref):
            return np.allclose(dock["xy"], ref["xy"], atol=1e-6, rtol=0) and np.isclose(
                dock["yaw_deg"], ref["yaw_deg"], atol=1e-5, rtol=0)
        self.prep = matches(LAYOUT["prep_dock"])
        if not self.prep and not matches(LAYOUT["robot_dock"]):
            raise ValueError(f"No stationary pilot calibration for dock {dock}")
        self.available_actions = PREP_ACTIONS if self.prep else STANDARD_ACTIONS
        self.arm = {s: [self.names.index(f"xarm_{s}_joint{i}") for i in range(1, 8)]
                    for s in ("left", "right")}
        self.jaw = {s: [self.names.index(f"xarm_{s}_finger_joint{i}") for i in (1, 2)]
                    for s in self.arm}
        self.side = "left" if self.prep else "right"
        self.phase = dict(left="home", right="home")
        self.closed = dict(left=False, right=False)
        self.door_open = False  # commanded, never observed
        self.command = None
        self.poses = _postures(self.prep)
        if not self.prep:
            plan = json.loads((ROOT / "validation/fridge_ik.json").read_text())
            if not matches({"xy": plan["dock_xy_layout_m"], "yaw_deg": plan["yaw_deg"]}):
                raise ValueError("Fridge calibration and robot dock disagree")
            self.handle = [p["q_rad"] for p in plan["waypoints"]]

    def target(self, action, measured_q):
        if action not in self.available_actions:
            raise ValueError(f"Unavailable skill at this dock: {action}")
        measured = np.asarray(measured_q, dtype=float)
        if measured.shape != (len(self.names),) or not np.isfinite(measured).all():
            raise ValueError("Expected one finite measured joint position per named DOF")
        if self.command is None:
            self.command = measured.copy()
        plan = []
        def drive(ticks, side=None, joints=None, opening=None):
            if joints is not None:
                self.command[self.arm[side]] = joints
            if opening is not None:
                # The second finger follows the first via the SDK mimic constraint.
                self.command[self.jaw[side]] = [opening, 0.]
                self.closed[side] = opening == 0.
            plan.append((ticks, self.command.copy()))

        def left_pose(key, ticks, opening=None):
            drive(ticks, "left", self.poses[key], opening)
            self.phase["left"] = key

        def retract_left():
            if self.phase["left"] == "home":
                return
            if self.phase["left"] == "table":
                left_pose("over_table", 85)
            if self.prep:
                left_pose("aisle", 120)
                left_pose("turn", 130)
                left_pose("edge_high", 150)
                left_pose("edge_low", 120)
            else:
                left_pose("approach", 100)
            drive(120, "left", self.home[self.arm["left"]])
            self.phase["left"] = "home"

        if action == "reach_handle":
            self.side = "right"
            if self.phase["right"] != "handle":
                if self.door_open:
                    drive(135, "right", self.handle[-1], .038)
                else:
                    drive(175, "right", self.handle[0], .038)
                    drive(65, "right", self.handle[1])
                    drive(65, "right", self.handle[2])
                self.phase["right"] = "handle"
        elif action in ("grip", "release"):
            opening = 0. if action == "grip" else (.012 if self.prep else .038)
            drive(95, self.side, opening=opening)
        elif action == "pull":
            if self.phase["right"] == "handle" and self.closed["right"] and not self.door_open:
                for q in self.handle[3:]:
                    drive(7, "right", q)
                drive(95)
                self.door_open = True
        elif action in ("reach_bowl", "reach_shelf", "place_shelf"):
            self.side = "left"
            # At the closed door, stop at the outside approach waypoint.
            goal = "grasp" if self.prep or self.door_open else "approach"
            if self.phase["left"] != goal:
                if self.prep and self.phase["left"] == "home":
                    left_pose("edge_low", 110, .012)
                    left_pose("edge_high", 120)
                    left_pose("turn", 150)
                    left_pose("aisle", 150)
                aperture = None if action == "place_shelf" else (.012 if self.prep else .038)
                left_pose("approach", 110, aperture)
                if goal == "grasp":
                    left_pose("near", 60)
                    left_pose("grasp", 85)
        elif action == "lift":
            if self.side == "left" and self.phase["left"] in ("near", "grasp", "approach"):
                left_pose("rise", 90)
                left_pose("clear", 90)
                drive(65)
        elif action == "place_table":
            self.side = "left"
            if self.phase["left"] != "table":
                if self.prep and self.phase["left"] == "home":
                    left_pose("edge_low", 110)
                    left_pose("edge_high", 120)
                    left_pose("turn", 150)
                    left_pose("aisle", 150)
                if self.phase["left"] in ("near", "grasp"):
                    left_pose("rise", 90)
                    left_pose("clear", 90)
                left_pose("over_table", 125)
                left_pose("table", 105)
        elif action == "close_door":
            self.side = "right"
            if self.door_open:
                retract_left()
                if self.phase["right"] != "handle":
                    drive(150, "right", self.handle[-1], .038)
                if not self.closed["right"]:
                    drive(90, "right", opening=0.)
                for q in reversed(self.handle[2:-1]):
                    drive(7, "right", q)
                drive(65)
                drive(75, "right", opening=.038)
                drive(65, "right", self.handle[1])
                drive(65, "right", self.handle[0])
                self.phase["right"] = "pregrasp"
                self.door_open = False
        elif action == "retract":
            if self.side == "left":
                retract_left()
            elif self.phase["right"] != "home":
                if self.phase["right"] == "handle" and not self.closed["right"] and not self.door_open:
                    drive(65, "right", self.handle[1])
                    drive(65, "right", self.handle[0])
                if self.phase["right"] != "handle" or not self.closed["right"]:
                    drive(150, "right", self.home[self.arm["right"]])
                    self.phase["right"] = "home"
        if not plan:
            drive(60)
        return plan
